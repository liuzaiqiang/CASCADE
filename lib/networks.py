# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn as nn，使后续代码可以访问对应库的接口。
import torch.nn as nn
# 导入 torch.nn.functional as F，使后续代码可以访问对应库的接口。
import torch.nn.functional as F

# 导入 logging，使后续代码可以访问对应库的接口。
import logging
# 从 scipy 引入 ndimage，供本文件的networks.py逻辑调用。
from scipy import ndimage

# 从 lib.project_paths 引入 PVT_WEIGHT，供本文件的networks.py逻辑调用。
from lib.project_paths import PVT_WEIGHT
# 从 lib.file_load_audit 引入 audit_load，供本文件的networks.py逻辑调用。
from lib.file_load_audit import audit_load
# 从 lib.pvtv2 引入 pvt_v2_b2，供本文件的networks.py逻辑调用。
from lib.pvtv2 import pvt_v2_b2
# 从 lib.decoders 引入 CASCADE，供本文件的networks.py逻辑调用。
from lib.decoders import CASCADE
# 从 lib.cnn_vit_backbone 引入 Transformer, SegmentationHead，供本文件的networks.py逻辑调用。
from lib.cnn_vit_backbone import Transformer, SegmentationHead

# 设置logger（logger）：计算或取得 logging.getLogger(__name__)，供当前 networks.py 中的后续语句使用。
logger = logging.getLogger(__name__)

# 定义 np2th 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW."""
    # 检查条件 conv；仅条件成立时进入下方分支，否则继续检查后续分支。
    if conv:
        # 设置weights（weights）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        weights = weights.transpose([3, 2, 0, 1])
    # 结束当前函数并将 torch.from_numpy(weights) 返回调用者，作为后续计算或判断的输入。
    return torch.from_numpy(weights)
    
# 该类把金字塔视觉Transformer编码器、级联注意力解码器、灰度输入适配层和四个分割预测头组合成一个完整网络。n_class表示最终输出通道数，Synapse包含背景和八器官共九通道，ACDC包含背景和三个前景共四通道，二分类息肉模型则使用单通道Logits。pretrained控制是否初始化编码器权重，训练一般开启，测试必须关闭后直接加载完整分割模型checkpoint。两个权重类型的参数键和用途不同，不能用PVT分类预训练权重替代完整分割权重。该类只定义模型前向和参数初始化，损失函数、优化器、评价指标、数据增强均由外部训练或测试入口负责。
# 定义 PVT_CASCADE 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class PVT_CASCADE(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, n_class=1, pretrained=True, pretrained_path=None):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(PVT_CASCADE, self).__init__()

        # conv block to convert single channel to 3 channels
        # 设置self.conv（self.conv）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.conv = nn.Sequential(
            # 调用 nn.Conv2d，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            nn.Conv2d(1, 3, kernel_size=1),
            # 调用 nn.BatchNorm2d，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            nn.BatchNorm2d(3),
            # 调用 nn.ReLU，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            nn.ReLU(inplace=True)
        )
        
        # backbone network initialization with pretrained weight
        # 设置self.backbone（self.backbone）：计算或取得 pvt_v2_b2() # [64, 128, 320, 512]，供当前 __init__ 中的后续语句使用。
        self.backbone = pvt_v2_b2()  # [64, 128, 320, 512]
        # 检查条件 pretrained；仅条件成立时进入下方分支，否则继续检查后续分支。
        if pretrained:
            # 导入 hashlib，使后续代码可以访问对应库的接口。
            import hashlib
            # 从 pathlib 引入 Path，供本文件的__init__逻辑调用。
            from pathlib import Path
            # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            path = Path(pretrained_path or PVT_WEIGHT)
            # 进入上下文 audit_load("encoder_pretrained", path, encoder="pvt_v2_b2", strict=True) as audit；退出时由上下文管理器负责释放资源或恢复状态。
            with audit_load("encoder_pretrained", path, encoder="pvt_v2_b2", strict=True) as audit:
                # 检查条件 not path.is_file()；仅条件成立时进入下方分支，否则继续检查后续分支。
                if not path.is_file():
                    # 显式抛出异常 FileNotFoundError(str(path))，停止当前无效流程，保留报错信息供排查。
                    raise FileNotFoundError(str(path))
                # 进入上下文 path.open("rb") as stream；退出时由上下文管理器负责释放资源或恢复状态。
                with path.open("rb") as stream:
                    # 设置digest（digest）：计算或取得 hashlib.sha256()，供当前 __init__ 中的后续语句使用。
                    digest = hashlib.sha256()
                    # 遍历 iter(lambda: stream.read(1024 * 1024), b"")，每次将当前元素绑定给 chunk，然后执行循环体。
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        # 调用 digest.update，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                        digest.update(chunk)
                # 设置save_model（save_model）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
                save_model = torch.load(str(path), map_location="cpu")
                # 设置model_dict（model_dict）：获取模型参数及持久缓冲区的状态字典，用于权重保存或核验。
                model_dict = self.backbone.state_dict()
                # 设置missing（missing）：计算或取得 sorted(set(model_dict) - set(save_model))，供当前 __init__ 中的后续语句使用。
                missing = sorted(set(model_dict) - set(save_model))
                # 设置unexpected（unexpected）：计算或取得 sorted(set(save_model) - set(model_dict))，供当前 __init__ 中的后续语句使用。
                unexpected = sorted(set(save_model) - set(model_dict))
                # 设置mismatch（mismatch）：计算或取得 sorted(k for k in model_dict.keys() & save_model.keys()，供当前 __init__ 中的后续语句使用。
                mismatch = sorted(k for k in model_dict.keys() & save_model.keys()
                                  if model_dict[k].shape != save_model[k].shape)
                # 设置matched（matched）：初始化容器，随后按需要填充数据或记录。
                matched = {k: v for k, v in save_model.items()
                           if k in model_dict and k not in mismatch}
                # 设置total（total）：计算或取得 sum(v.numel() for v in model_dict.values())，供当前 __init__ 中的后续语句使用。
                total = sum(v.numel() for v in model_dict.values())
                # 设置ratio（ratio）：计算或取得 sum(v.numel() for v in matched.values()) / total，供当前 __init__ 中的后续语句使用。
                ratio = sum(v.numel() for v in matched.values()) / total
                # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
                print("PVT pretrained SHA256:", digest.hexdigest(), "matched element ratio:", ratio)
                # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
                print("Matched:", sorted(matched), "Missing:", missing,
                      "Unexpected:", unexpected, "Shape mismatch:", mismatch)
                # 分类头不属于特征提取器；其他缺失的特征参数不能静默随机初始化。
                # 设置allowed（allowed）：初始化容器，随后按需要填充数据或记录。
                allowed = {"head.weight", "head.bias"}
                if (set(missing) - allowed or set(mismatch) - allowed
                        or set(unexpected) - allowed):
                    # 显式抛出异常 RuntimeError("Unexpected PVT pretrained incompatibility; inspect keys above")，停止当前无效流程，保留报错信息供排查。
                    raise RuntimeError("Unexpected PVT pretrained incompatibility; inspect keys above")
                # 调用 model_dict.update，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                model_dict.update({k: v for k, v in matched.items() if k not in allowed})
                # 将checkpoint中的参数映射到模型对应层；strict参数决定是否拒绝缺失或多余参数键。
                self.backbone.load_state_dict(model_dict, strict=True)
                # 调用 audit.update，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                audit.update(sha256=digest.hexdigest(), matched_element_ratio=ratio,
                             # 设置matched_keys（matched_keys）：计算或取得 len(matched), missing_keys=missing,，供当前 __init__ 中的后续语句使用。
                             matched_keys=len(matched), missing_keys=missing,
                             # 设置unexpected_keys（unexpected_keys）：计算或取得 unexpected, shape_mismatch=mismatch)，供当前 __init__ 中的后续语句使用。
                             unexpected_keys=unexpected, shape_mismatch=mismatch)
        
        # decoder initialization
        # 设置self.decoder（self.decoder）：计算或取得 CASCADE(channels=[512, 320, 128, 64])，供当前 __init__ 中的后续语句使用。
        self.decoder = CASCADE(channels=[512, 320, 128, 64])
        
        # Prediction heads initialization
        # 设置self.out_head1（self.out_head1）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
        self.out_head1 = nn.Conv2d(512, n_class, 1)
        # 设置self.out_head2（self.out_head2）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
        self.out_head2 = nn.Conv2d(320, n_class, 1)
        # 设置self.out_head3（self.out_head3）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
        self.out_head3 = nn.Conv2d(128, n_class, 1)
        # 设置self.out_head4（self.out_head4）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
        self.out_head4 = nn.Conv2d(64, n_class, 1)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x):
        
        # if grayscale input, convert to 3 channels
        # 单通道医学图像需要通过可训练的一乘一卷积映射到三通道，才能匹配预训练编码器的输入接口。这与直接将灰度值复制三遍不同：卷积可以为三个输出通道学习不同的比例与偏置，批归一化调整响应分布，ReLU提供非线性表达。三通道RGB息肉图像直接跳过该分支，因此此时适配层没有参与前向计算，也可能不获得梯度。不能据此认定模型中存在无效参数或训练故障；判断应结合实际数据模态及执行路径。对于Synapse训练，输入通常为批大小乘一乘高乘宽，经过适配后成为批大小乘三乘高乘宽。该操作不会改变器官标注或类别数。
        # 检查条件 x.size()[1] == 1；仅条件成立时进入下方分支，否则继续检查后续分支。
        if x.size()[1] == 1:
            # 设置当前特征张量（x）：计算或取得 self.conv(x)，供当前 forward 中的后续语句使用。
            x = self.conv(x)
        
        # transformer backbone as encoder
        # 编码器前向返回四个层级的二维特征，而不是单一分类向量。PVTv2-B2使用分级的重叠Patch嵌入、注意力和前馈网络构建特征金字塔，使浅层保留较多定位细节而深层包含更大范围的语义上下文。对于二百二十四乘二百二十四的输入，四层高宽预计为五十六、二十八、十四和七，通道数依次为六十四、一百二十八、三百二十和五百一十二。解码器需要这些多尺度张量，因此不能直接调用分类模型的最终分类头输出代替这里的结果。若输入不是预期尺寸，实际形状需要按卷积步长和填充规则检查，不能仅依据理论倍数强行假设。
        # 设置x1, x2, x3, x4（x1, x2, x3, x4）：计算或取得 self.backbone(x)，供当前 forward 中的后续语句使用。
        x1, x2, x3, x4 = self.backbone(x)
        
        # decoder
        # 最深层编码特征x4作为级联解码起点，其余三层编码特征按照从深到浅的逆序传入跳跃连接列表。注意列表的顺序是语义和空间尺度的契约，而不是可以随意重排的集合。解码器第一轮上采样会与x3对应，随后依次与x2、x1融合；若交换顺序，将导致空间尺寸或通道数无法匹配，甚至产生错误的语义融合。返回的四个变量名称虽然从x1_o编号到x4_o，但实际空间尺度由解码器返回顺序决定，第一个输出最粗、第四个最细。理解这一命名差异有助于避免把预测头p1误认为最终高分辨率头，也便于在可视化钩子中正确定位模块。
        # 设置x1_o, x2_o, x3_o, x4_o（x1_o, x2_o, x3_o, x4_o）：计算或取得 self.decoder(x4, [x3, x2, x1])，供当前 forward 中的后续语句使用。
        x1_o, x2_o, x3_o, x4_o = self.decoder(x4, [x3, x2, x1])
        
        # prediction heads  
        # 设置第一预测头输出（p1）：计算或取得 self.out_head1(x1_o)，供当前 forward 中的后续语句使用。
        p1 = self.out_head1(x1_o)
        # 设置第二预测头输出（p2）：计算或取得 self.out_head2(x2_o)，供当前 forward 中的后续语句使用。
        p2 = self.out_head2(x2_o)
        # 设置第三预测头输出（p3）：计算或取得 self.out_head3(x3_o)，供当前 forward 中的后续语句使用。
        p3 = self.out_head3(x3_o)
        # 设置第四预测头输出（p4）：计算或取得 self.out_head4(x4_o)，供当前 forward 中的后续语句使用。
        p4 = self.out_head4(x4_o)
        
        # 最深层预测头已经将解码特征的通道投影为类别Logits，但其空间尺寸只有网络输入的约三十二分之一，因此需要双线性插值把它恢复到原网络输入分辨率。在二百二十四输入时，七乘七的Logits经过三十二倍放大得到二百二十四乘二百二十四。插值不是额外的可训练分割头，也不会引入新的卷积权重；它在连续数值空间计算相邻位置的加权组合，并允许梯度回传到低分辨率预测头。应区分这里的Logits插值与标签掩膜的重采样：多分类离散标签通常需要最近邻插值，而Logits可以双线性插值。原作者四个头分别使用对应倍率，避免更改其输出机制。
        # 设置第一预测头输出（p1）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
        p1 = F.interpolate(p1, scale_factor=32, mode='bilinear')
        # 设置第二预测头输出（p2）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
        p2 = F.interpolate(p2, scale_factor=16, mode='bilinear')
        # 设置第三预测头输出（p3）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
        p3 = F.interpolate(p3, scale_factor=8, mode='bilinear')
        # 设置第四预测头输出（p4）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
        p4 = F.interpolate(p4, scale_factor=4, mode='bilinear')  
        # 结束当前函数并将 p1, p2, p3, p4 返回调用者，作为后续计算或判断的输入。
        return p1, p2, p3, p4

# 该变体使用混合CNN和ViT作为编码器，复用相同的级联注意力解码思想，但具有与PVT变体不同的特征尺寸、通道配置和预训练权重格式。混合编码器由卷积主干提供空间特征及跳连，由视觉Transformer提供深层Token表示；解码前要把Token序列重新排列为二维特征图。由于两个变体的通道数量与参数命名不同，完整分割权重不能相互加载。原作者Synapse训练脚本默认实例化这一变体，本分支因PVT对比目标保留可切换入口，默认PVT而非原作者默认Trans。若进行严格原始入口复现，应显式指定TransCASCADE并确认ViT预训练文件和配置一致。
# 定义 TransCASCADE 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class TransCASCADE(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, config, img_size=224, num_classes=21843, zero_head=False, vis=False):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(TransCASCADE, self).__init__()
        # 设置self.num_classes（self.num_classes）：计算或取得 num_classes，供当前 __init__ 中的后续语句使用。
        self.num_classes = num_classes
        # 设置self.zero_head（self.zero_head）：计算或取得 zero_head，供当前 __init__ 中的后续语句使用。
        self.zero_head = zero_head
        # 设置self.classifier（self.classifier）：计算或取得 config.classifier，供当前 __init__ 中的后续语句使用。
        self.classifier = config.classifier
        # 设置self.img_size（self.img_size）：计算或取得 img_size，供当前 __init__ 中的后续语句使用。
        self.img_size = img_size
        
        # conv block to convert single channel to 3 channels
        # 设置self.conv（self.conv）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.conv = nn.Sequential(
            # 调用 nn.Conv2d，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            nn.Conv2d(1, 3, kernel_size=1),
            # 调用 nn.BatchNorm2d，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            nn.BatchNorm2d(3),
            # 调用 nn.ReLU，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            nn.ReLU(inplace=True)
        )
        
        # hybrid CNN-transformer backbone
        # 设置self.transformer（self.transformer）：计算或取得 Transformer(config, self.img_size, vis)，供当前 __init__ 中的后续语句使用。
        self.transformer = Transformer(config, self.img_size, vis)
        # 设置head_channels（head_channels）：计算或取得 512，供当前 __init__ 中的后续语句使用。
        head_channels = 512
        
        # decoder initialization
        # 设置self.decoder（self.decoder）：计算或取得 CASCADE(channels=[768,512,256,64])，供当前 __init__ 中的后续语句使用。
        self.decoder = CASCADE(channels=[768,512,256,64])
        
        # prediction heads
        # 设置self.segmentation_head1（self.segmentation_head1）：计算或取得 SegmentationHead(，供当前 __init__ 中的后续语句使用。
        self.segmentation_head1 = SegmentationHead(
            # 设置in_channels（in_channels）：计算或取得 768,，供当前 __init__ 中的后续语句使用。
            in_channels=768,
            # 设置out_channels（out_channels）：计算或取得 config['n_classes'],，供当前 __init__ 中的后续语句使用。
            out_channels=config['n_classes'],
            # 设置kernel_size（kernel_size）：计算或取得 1,，供当前 __init__ 中的后续语句使用。
            kernel_size=1,
            # 设置upsampling（upsampling）：计算或取得 16,，供当前 __init__ 中的后续语句使用。
            upsampling=16,
        )
        # 设置self.segmentation_head2（self.segmentation_head2）：计算或取得 SegmentationHead(，供当前 __init__ 中的后续语句使用。
        self.segmentation_head2 = SegmentationHead(
            # 设置in_channels（in_channels）：计算或取得 512,，供当前 __init__ 中的后续语句使用。
            in_channels=512,
            # 设置out_channels（out_channels）：计算或取得 config['n_classes'],，供当前 __init__ 中的后续语句使用。
            out_channels=config['n_classes'],
            # 设置kernel_size（kernel_size）：计算或取得 1,，供当前 __init__ 中的后续语句使用。
            kernel_size=1,
            # 设置upsampling（upsampling）：计算或取得 8,，供当前 __init__ 中的后续语句使用。
            upsampling=8,
        )
        # 设置self.segmentation_head3（self.segmentation_head3）：计算或取得 SegmentationHead(，供当前 __init__ 中的后续语句使用。
        self.segmentation_head3 = SegmentationHead(
            # 设置in_channels（in_channels）：计算或取得 256,，供当前 __init__ 中的后续语句使用。
            in_channels=256,
            # 设置out_channels（out_channels）：计算或取得 config['n_classes'],，供当前 __init__ 中的后续语句使用。
            out_channels=config['n_classes'],
            # 设置kernel_size（kernel_size）：计算或取得 1,，供当前 __init__ 中的后续语句使用。
            kernel_size=1,
            # 设置upsampling（upsampling）：计算或取得 4,，供当前 __init__ 中的后续语句使用。
            upsampling=4,
        )
        # 设置self.segmentation_head4（self.segmentation_head4）：计算或取得 SegmentationHead(，供当前 __init__ 中的后续语句使用。
        self.segmentation_head4 = SegmentationHead(
            # 设置in_channels（in_channels）：计算或取得 64,，供当前 __init__ 中的后续语句使用。
            in_channels=64,
            # 设置out_channels（out_channels）：计算或取得 config['n_classes'],，供当前 __init__ 中的后续语句使用。
            out_channels=config['n_classes'],
            # 设置kernel_size（kernel_size）：计算或取得 1,，供当前 __init__ 中的后续语句使用。
            kernel_size=1,
            # 设置upsampling（upsampling）：计算或取得 2，供当前 __init__ 中的后续语句使用。
            upsampling=2
        )
        # 设置self.config（self.config）：计算或取得 config，供当前 __init__ 中的后续语句使用。
        self.config = config
        
        # 设置self.dropout（self.dropout）：构造指定的激活、正则化或恒等操作，具体行为由对应PyTorch模块决定。
        self.dropout = nn.Dropout(0.1)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x, im_size=224):
        
        # 检查条件 x.size()[1] == 1；仅条件成立时进入下方分支，否则继续检查后续分支。
        if x.size()[1] == 1:
            # 设置当前特征张量（x）：计算或取得 self.conv(x)，供当前 forward 中的后续语句使用。
            x = self.conv(x)
         
        # 设置x, attn_weights, features（x, attn_weights, features）：计算或取得 self.transformer(x, im_size) # (B, n_patch, hidden)，供当前 forward 中的后续语句使用。
        x, attn_weights, features = self.transformer(x, im_size)  # (B, n_patch, hidden)
        # 设置B, n_patch, hidden（B, n_patch, hidden）：计算或取得 x.size() # reshape from (B, n_patch, hidden) to (B, h, w, hidden)，供当前 forward 中的后续语句使用。
        B, n_patch, hidden = x.size()  # reshape from (B, n_patch, hidden) to (B, h, w, hidden)
        # 设置h, w（h, w）：计算或取得 int(np.sqrt(n_patch)), int(np.sqrt(n_patch))，供当前 forward 中的后续语句使用。
        h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.permute(0, 2, 1)
        # 设置当前特征张量（x）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
        x = x.contiguous().view(B, hidden, h, w)

        # 设置x1_o, x2_o, x3_o, x4_o（x1_o, x2_o, x3_o, x4_o）：计算或取得 self.decoder(x, features)，供当前 forward 中的后续语句使用。
        x1_o, x2_o, x3_o, x4_o = self.decoder(x, features)

        # 设置第一预测头输出（p1）：计算或取得 self.dropout(self.segmentation_head1(x1_o))，供当前 forward 中的后续语句使用。
        p1 = self.dropout(self.segmentation_head1(x1_o))
        # 设置第二预测头输出（p2）：计算或取得 self.dropout(self.segmentation_head2(x2_o))，供当前 forward 中的后续语句使用。
        p2 = self.dropout(self.segmentation_head2(x2_o))
        # 设置第三预测头输出（p3）：计算或取得 self.dropout(self.segmentation_head3(x3_o))，供当前 forward 中的后续语句使用。
        p3 = self.dropout(self.segmentation_head3(x3_o))
        # 设置第四预测头输出（p4）：计算或取得 self.dropout(self.segmentation_head4(x4_o))，供当前 forward 中的后续语句使用。
        p4 = self.dropout(self.segmentation_head4(x4_o))
        # 结束当前函数并将 p1, p2, p3, p4 返回调用者，作为后续计算或判断的输入。
        return p1, p2, p3, p4

    # 该方法专门处理混合CNN-ViT编码器的原始NumPy预训练权重。Google发布的权重布局与PyTorch卷积核布局存在差异，部分参数需要转置，位置编码在Token网格大小不同的时候需要移除分类Token或做空间插值。加载过程关闭梯度计算，将外部数组复制到现有模型参数中，而不是重新定义网络模块。需要特别注意这些权重用于初始化训练而不是最终测试，它们并不包含本项目已经学习到的四个分割头和级联解码器全部参数。实际加载时若参数键不存在或形状不匹配，应直接报错并检查权重来源和模型配置，不能静默忽略大量编码器参数后仍声称使用了预训练。
    # 定义 load_from 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def load_from(self, weights):
        # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
        with torch.no_grad():

            # 设置res_weight（res_weight）：计算或取得 weights，供当前 load_from 中的后续语句使用。
            res_weight = weights
            # 调用 self.transformer.embeddings.patch_embeddings.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.transformer.embeddings.patch_embeddings.weight.copy_(np2th(weights["embedding/kernel"], conv=True))
            # 调用 self.transformer.embeddings.patch_embeddings.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.transformer.embeddings.patch_embeddings.bias.copy_(np2th(weights["embedding/bias"]))

            # 调用 self.transformer.encoder.encoder_norm.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.transformer.encoder.encoder_norm.weight.copy_(np2th(weights["Transformer/encoder_norm/scale"]))
            # 调用 self.transformer.encoder.encoder_norm.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.transformer.encoder.encoder_norm.bias.copy_(np2th(weights["Transformer/encoder_norm/bias"]))

            # 设置posemb（posemb）：计算或取得 np2th(weights["Transformer/posembed_input/pos_embedding"])，供当前 load_from 中的后续语句使用。
            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])

            # 设置posemb_new（posemb_new）：计算或取得 self.transformer.embeddings.position_embeddings，供当前 load_from 中的后续语句使用。
            posemb_new = self.transformer.embeddings.position_embeddings
            # 检查条件 posemb.size() == posemb_new.size()；仅条件成立时进入下方分支，否则继续检查后续分支。
            if posemb.size() == posemb_new.size():
                # 调用 self.transformer.embeddings.position_embeddings.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            # 检查条件 posemb.size()[1]-1 == posemb_new.size()[1]；仅条件成立时进入下方分支，否则继续检查后续分支。
            elif posemb.size()[1]-1 == posemb_new.size()[1]:
                # 设置posemb（posemb）：计算或取得 posemb[:, 1:]，供当前 load_from 中的后续语句使用。
                posemb = posemb[:, 1:]
                # 调用 self.transformer.embeddings.position_embeddings.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            # 上述条件不成立时执行此备用分支。
            else:
                # 调用 logger.info，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                logger.info("load_pretrained: resized variant: %s to %s" % (posemb.size(), posemb_new.size()))
                # 设置ntok_new（ntok_new）：计算或取得 posemb_new.size(1)，供当前 load_from 中的后续语句使用。
                ntok_new = posemb_new.size(1)
                # 检查条件 self.classifier == "seg"；仅条件成立时进入下方分支，否则继续检查后续分支。
                if self.classifier == "seg":
                    # 设置_, posemb_grid（_, posemb_grid）：计算或取得 posemb[:, :1], posemb[0, 1:]，供当前 load_from 中的后续语句使用。
                    _, posemb_grid = posemb[:, :1], posemb[0, 1:]
                # 设置gs_old（gs_old）：计算或取得 int(np.sqrt(len(posemb_grid)))，供当前 load_from 中的后续语句使用。
                gs_old = int(np.sqrt(len(posemb_grid)))
                # 设置gs_new（gs_new）：计算或取得 int(np.sqrt(ntok_new))，供当前 load_from 中的后续语句使用。
                gs_new = int(np.sqrt(ntok_new))
                # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
                print('load_pretrained: grid-size from %s to %s' % (gs_old, gs_new))
                # 设置posemb_grid（posemb_grid）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                # 设置zoom（zoom）：计算或取得 (gs_new / gs_old, gs_new / gs_old, 1)，供当前 load_from 中的后续语句使用。
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                # 设置posemb_grid（posemb_grid）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)  # th2np
                # 设置posemb_grid（posemb_grid）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                # 设置posemb（posemb）：计算或取得 posemb_grid，供当前 load_from 中的后续语句使用。
                posemb = posemb_grid
                # 调用 self.transformer.embeddings.position_embeddings.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                self.transformer.embeddings.position_embeddings.copy_(np2th(posemb))

            # Encoder whole
            # 遍历 self.transformer.encoder.named_children()，每次将当前元素绑定给 bname, block，然后执行循环体。
            for bname, block in self.transformer.encoder.named_children():
                # 遍历 block.named_children()，每次将当前元素绑定给 uname, unit，然后执行循环体。
                for uname, unit in block.named_children():
                    # 调用 unit.load_from，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                    unit.load_from(weights, n_block=uname)

            # 检查条件 self.transformer.embeddings.hybrid；仅条件成立时进入下方分支，否则继续检查后续分支。
            if self.transformer.embeddings.hybrid:
                # 调用 self.transformer.embeddings.hybrid_model.root.conv.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                self.transformer.embeddings.hybrid_model.root.conv.weight.copy_(np2th(res_weight["conv_root/kernel"], conv=True))
                # 设置gn_weight（gn_weight）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
                gn_weight = np2th(res_weight["gn_root/scale"]).view(-1)
                # 设置gn_bias（gn_bias）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
                gn_bias = np2th(res_weight["gn_root/bias"]).view(-1)
                # 调用 self.transformer.embeddings.hybrid_model.root.gn.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                self.transformer.embeddings.hybrid_model.root.gn.weight.copy_(gn_weight)
                # 调用 self.transformer.embeddings.hybrid_model.root.gn.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                self.transformer.embeddings.hybrid_model.root.gn.bias.copy_(gn_bias)

                # 遍历 self.transformer.embeddings.hybrid_model.body.named_children()，每次将当前元素绑定给 bname, block，然后执行循环体。
                for bname, block in self.transformer.embeddings.hybrid_model.body.named_children():
                    # 遍历 block.named_children()，每次将当前元素绑定给 uname, unit，然后执行循环体。
                    for uname, unit in block.named_children():
                        # 调用 unit.load_from，执行当前 load_from 所需的操作；参数决定处理对象和行为。
                        unit.load_from(res_weight, n_block=bname, n_unit=uname)                        
        
# 检查条件 __name__ == '__main__'；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == '__main__':
    # 设置分割网络（model）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
    model = PVT_CASCADE().cuda()
    # 设置input_tensor（input_tensor）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
    input_tensor = torch.randn(1, 3, 352, 352).cuda()

    # 设置p1, p2, p3, p4（p1, p2, p3, p4）：计算或取得 model(input_tensor)，供当前 load_from 中的后续语句使用。
    p1, p2, p3, p4 = model(input_tensor)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print(p1.size(), p2.size(), p3.size(), p4.size())

