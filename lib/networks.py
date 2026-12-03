import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import logging
from scipy import ndimage

from lib.project_paths import PVT_WEIGHT
from lib.file_load_audit import audit_load
from lib.pvtv2 import pvt_v2_b2
from lib.decoders import CASCADE
from lib.cnn_vit_backbone import Transformer, SegmentationHead

logger = logging.getLogger(__name__)

def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW."""
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)
    
# 该类把金字塔视觉Transformer编码器、级联注意力解码器、灰度输入适配层和四个分割预测头组合成一个完整网络。n_class表示最终输出通道数，Synapse包含背景和八器官共九通道，ACDC包含背景和三个前景共四通道，二分类息肉模型则使用单通道Logits。pretrained控制是否初始化编码器权重，训练一般开启，测试必须关闭后直接加载完整分割模型checkpoint。两个权重类型的参数键和用途不同，不能用PVT分类预训练权重替代完整分割权重。该类只定义模型前向和参数初始化，损失函数、优化器、评价指标、数据增强均由外部训练或测试入口负责。
class PVT_CASCADE(nn.Module):
    def __init__(self, n_class=1, pretrained=True, pretrained_path=None):
        super(PVT_CASCADE, self).__init__()

        # conv block to convert single channel to 3 channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )
        
        # backbone network initialization with pretrained weight
        self.backbone = pvt_v2_b2()  # [64, 128, 320, 512]
        if pretrained:
            import hashlib
            from pathlib import Path
            path = Path(pretrained_path or PVT_WEIGHT)
            with audit_load("encoder_pretrained", path, encoder="pvt_v2_b2", strict=True) as audit:
                if not path.is_file():
                    raise FileNotFoundError(str(path))
                with path.open("rb") as stream:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                save_model = torch.load(str(path), map_location="cpu")
                model_dict = self.backbone.state_dict()
                missing = sorted(set(model_dict) - set(save_model))
                unexpected = sorted(set(save_model) - set(model_dict))
                mismatch = sorted(k for k in model_dict.keys() & save_model.keys()
                                  if model_dict[k].shape != save_model[k].shape)
                matched = {k: v for k, v in save_model.items()
                           if k in model_dict and k not in mismatch}
                total = sum(v.numel() for v in model_dict.values())
                ratio = sum(v.numel() for v in matched.values()) / total
                print("PVT pretrained SHA256:", digest.hexdigest(), "matched element ratio:", ratio)
                print("Matched:", sorted(matched), "Missing:", missing,
                      "Unexpected:", unexpected, "Shape mismatch:", mismatch)
                # 分类头不属于特征提取器；其他缺失的特征参数不能静默随机初始化。
                allowed = {"head.weight", "head.bias"}
                if (set(missing) - allowed or set(mismatch) - allowed
                        or set(unexpected) - allowed):
                    raise RuntimeError("Unexpected PVT pretrained incompatibility; inspect keys above")
                model_dict.update({k: v for k, v in matched.items() if k not in allowed})
                self.backbone.load_state_dict(model_dict, strict=True)
                audit.update(sha256=digest.hexdigest(), matched_element_ratio=ratio,
                             matched_keys=len(matched), missing_keys=missing,
                             unexpected_keys=unexpected, shape_mismatch=mismatch)
        
        # decoder initialization
        self.decoder = CASCADE(channels=[512, 320, 128, 64])
        
        # Prediction heads initialization
        self.out_head1 = nn.Conv2d(512, n_class, 1)
        self.out_head2 = nn.Conv2d(320, n_class, 1)
        self.out_head3 = nn.Conv2d(128, n_class, 1)
        self.out_head4 = nn.Conv2d(64, n_class, 1)

    def forward(self, x):
        
        # if grayscale input, convert to 3 channels
        # 单通道医学图像需要通过可训练的一乘一卷积映射到三通道，才能匹配预训练编码器的输入接口。这与直接将灰度值复制三遍不同：卷积可以为三个输出通道学习不同的比例与偏置，批归一化调整响应分布，ReLU提供非线性表达。三通道RGB息肉图像直接跳过该分支，因此此时适配层没有参与前向计算，也可能不获得梯度。不能据此认定模型中存在无效参数或训练故障；判断应结合实际数据模态及执行路径。对于Synapse训练，输入通常为批大小乘一乘高乘宽，经过适配后成为批大小乘三乘高乘宽。该操作不会改变器官标注或类别数。
        if x.size()[1] == 1:
            x = self.conv(x)
        
        # transformer backbone as encoder
        # 编码器前向返回四个层级的二维特征，而不是单一分类向量。PVTv2-B2使用分级的重叠Patch嵌入、注意力和前馈网络构建特征金字塔，使浅层保留较多定位细节而深层包含更大范围的语义上下文。对于二百二十四乘二百二十四的输入，四层高宽预计为五十六、二十八、十四和七，通道数依次为六十四、一百二十八、三百二十和五百一十二。解码器需要这些多尺度张量，因此不能直接调用分类模型的最终分类头输出代替这里的结果。若输入不是预期尺寸，实际形状需要按卷积步长和填充规则检查，不能仅依据理论倍数强行假设。
        x1, x2, x3, x4 = self.backbone(x)
        
        # decoder
        # 最深层编码特征x4作为级联解码起点，其余三层编码特征按照从深到浅的逆序传入跳跃连接列表。注意列表的顺序是语义和空间尺度的契约，而不是可以随意重排的集合。解码器第一轮上采样会与x3对应，随后依次与x2、x1融合；若交换顺序，将导致空间尺寸或通道数无法匹配，甚至产生错误的语义融合。返回的四个变量名称虽然从x1_o编号到x4_o，但实际空间尺度由解码器返回顺序决定，第一个输出最粗、第四个最细。理解这一命名差异有助于避免把预测头p1误认为最终高分辨率头，也便于在可视化钩子中正确定位模块。
        x1_o, x2_o, x3_o, x4_o = self.decoder(x4, [x3, x2, x1])
        
        # prediction heads  
        p1 = self.out_head1(x1_o)
        p2 = self.out_head2(x2_o)
        p3 = self.out_head3(x3_o)
        p4 = self.out_head4(x4_o)
        
        # 最深层预测头已经将解码特征的通道投影为类别Logits，但其空间尺寸只有网络输入的约三十二分之一，因此需要双线性插值把它恢复到原网络输入分辨率。在二百二十四输入时，七乘七的Logits经过三十二倍放大得到二百二十四乘二百二十四。插值不是额外的可训练分割头，也不会引入新的卷积权重；它在连续数值空间计算相邻位置的加权组合，并允许梯度回传到低分辨率预测头。应区分这里的Logits插值与标签掩膜的重采样：多分类离散标签通常需要最近邻插值，而Logits可以双线性插值。原作者四个头分别使用对应倍率，避免更改其输出机制。
        p1 = F.interpolate(p1, scale_factor=32, mode='bilinear')
        p2 = F.interpolate(p2, scale_factor=16, mode='bilinear')
        p3 = F.interpolate(p3, scale_factor=8, mode='bilinear')
        p4 = F.interpolate(p4, scale_factor=4, mode='bilinear')  
        return p1, p2, p3, p4

# 该变体使用混合CNN和ViT作为编码器，复用相同的级联注意力解码思想，但具有与PVT变体不同的特征尺寸、通道配置和预训练权重格式。混合编码器由卷积主干提供空间特征及跳连，由视觉Transformer提供深层Token表示；解码前要把Token序列重新排列为二维特征图。由于两个变体的通道数量与参数命名不同，完整分割权重不能相互加载。原作者Synapse训练脚本默认实例化这一变体，本分支因PVT对比目标保留可切换入口，默认PVT而非原作者默认Trans。若进行严格原始入口复现，应显式指定TransCASCADE并确认ViT预训练文件和配置一致。
class TransCASCADE(nn.Module):
    def __init__(self, config, img_size=224, num_classes=21843, zero_head=False, vis=False):
        super(TransCASCADE, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.classifier = config.classifier
        self.img_size = img_size
        
        # conv block to convert single channel to 3 channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )
        
        # hybrid CNN-transformer backbone
        self.transformer = Transformer(config, self.img_size, vis)
        head_channels = 512
        
        # decoder initialization
        self.decoder = CASCADE(channels=[768,512,256,64])
        
        # prediction heads
        self.segmentation_head1 = SegmentationHead(
            in_channels=768,
            out_channels=config['n_classes'],
            kernel_size=1,
            upsampling=16,
        )
        self.segmentation_head2 = SegmentationHead(
            in_channels=512,
            out_channels=config['n_classes'],
            kernel_size=1,
            upsampling=8,
        )
        self.segmentation_head3 = SegmentationHead(
            in_channels=256,
            out_channels=config['n_classes'],
            kernel_size=1,
            upsampling=4,
        )
        self.segmentation_head4 = SegmentationHead(
            in_channels=64,
            out_channels=config['n_classes'],
            kernel_size=1,
            upsampling=2
        )
        self.config = config
        
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, im_size=224):
        
        if x.size()[1] == 1:
            x = self.conv(x)
         
        x, attn_weights, features = self.transformer(x, im_size)  # (B, n_patch, hidden)
        B, n_patch, hidden = x.size()  # reshape from (B, n_patch, hidden) to (B, h, w, hidden)
        h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
        x = x.permute(0, 2, 1)
        x = x.contiguous().view(B, hidden, h, w)

        x1_o, x2_o, x3_o, x4_o = self.decoder(x, features)

        p1 = self.dropout(self.segmentation_head1(x1_o))
        p2 = self.dropout(self.segmentation_head2(x2_o))
        p3 = self.dropout(self.segmentation_head3(x3_o))
        p4 = self.dropout(self.segmentation_head4(x4_o))
        return p1, p2, p3, p4

    # 该方法专门处理混合CNN-ViT编码器的原始NumPy预训练权重。Google发布的权重布局与PyTorch卷积核布局存在差异，部分参数需要转置，位置编码在Token网格大小不同的时候需要移除分类Token或做空间插值。加载过程关闭梯度计算，将外部数组复制到现有模型参数中，而不是重新定义网络模块。需要特别注意这些权重用于初始化训练而不是最终测试，它们并不包含本项目已经学习到的四个分割头和级联解码器全部参数。实际加载时若参数键不存在或形状不匹配，应直接报错并检查权重来源和模型配置，不能静默忽略大量编码器参数后仍声称使用了预训练。
    def load_from(self, weights):
        with torch.no_grad():

            res_weight = weights
            self.transformer.embeddings.patch_embeddings.weight.copy_(np2th(weights["embedding/kernel"], conv=True))
            self.transformer.embeddings.patch_embeddings.bias.copy_(np2th(weights["embedding/bias"]))

            self.transformer.encoder.encoder_norm.weight.copy_(np2th(weights["Transformer/encoder_norm/scale"]))
            self.transformer.encoder.encoder_norm.bias.copy_(np2th(weights["Transformer/encoder_norm/bias"]))

            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])

            posemb_new = self.transformer.embeddings.position_embeddings
            if posemb.size() == posemb_new.size():
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            elif posemb.size()[1]-1 == posemb_new.size()[1]:
                posemb = posemb[:, 1:]
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            else:
                logger.info("load_pretrained: resized variant: %s to %s" % (posemb.size(), posemb_new.size()))
                ntok_new = posemb_new.size(1)
                if self.classifier == "seg":
                    _, posemb_grid = posemb[:, :1], posemb[0, 1:]
                gs_old = int(np.sqrt(len(posemb_grid)))
                gs_new = int(np.sqrt(ntok_new))
                print('load_pretrained: grid-size from %s to %s' % (gs_old, gs_new))
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)  # th2np
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                posemb = posemb_grid
                self.transformer.embeddings.position_embeddings.copy_(np2th(posemb))

            # Encoder whole
            for bname, block in self.transformer.encoder.named_children():
                for uname, unit in block.named_children():
                    unit.load_from(weights, n_block=uname)

            if self.transformer.embeddings.hybrid:
                self.transformer.embeddings.hybrid_model.root.conv.weight.copy_(np2th(res_weight["conv_root/kernel"], conv=True))
                gn_weight = np2th(res_weight["gn_root/scale"]).view(-1)
                gn_bias = np2th(res_weight["gn_root/bias"]).view(-1)
                self.transformer.embeddings.hybrid_model.root.gn.weight.copy_(gn_weight)
                self.transformer.embeddings.hybrid_model.root.gn.bias.copy_(gn_bias)

                for bname, block in self.transformer.embeddings.hybrid_model.body.named_children():
                    for uname, unit in block.named_children():
                        unit.load_from(res_weight, n_block=bname, n_unit=uname)                        
        
if __name__ == '__main__':
    model = PVT_CASCADE().cuda()
    input_tensor = torch.randn(1, 3, 352, 352).cuda()

    p1, p2, p3, p4 = model(input_tensor)
    print(p1.size(), p2.size(), p3.size(), p4.size())

