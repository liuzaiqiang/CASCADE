import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

from PIL import Image
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import scipy.misc     

# 双卷积细化单元是各级解码特征恢复的基础操作。输入和输出都是四维张量，批大小与高宽不变，通道数通过第一层卷积从ch_in转换为ch_out，第二层继续在目标通道空间中提取局部特征。两个三乘三卷积之间插入批归一化与非线性激活，因此不能简单视为单个五乘五卷积。其有效感受野在理想步长一情况下扩大，但具有不同参数化及非线性表达能力。复现时需要保留原始卷积偏置、归一化、激活和层顺序，不应仅因为新的卷积模块可能提升指标就替换此处。此模块与上采样不同，不改变空间尺度；也与预测头不同，不直接输出类别概率。
class conv_block(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(conv_block,self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self,x):
        x = self.conv(x)
        return x

# 该模块把粗尺度解码特征放大到下一层跳连的空间尺度，并将通道数转换成与跳跃特征相匹配的数量。原实现未显式指定Upsample的mode，因此采用PyTorch默认的最近邻插值，而不是双线性插值或可学习重采样。插值本身没有训练参数，后面的三乘三卷积则可以学习局部细化和通道映射。假设输入为五百一十二通道七乘七，第一层上采样以后成为五百一十二通道十四乘十四，卷积将其映射到三百二十通道。这个过程只创建下一尺度的特征表示，并不能凭空重建已经丢失的真实边界信息；跳连融合补充浅层的高分辨率定位线索。
class up_conv(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(up_conv,self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ch_in,ch_out,kernel_size=3,stride=1,padding=1,bias=True),
		    nn.BatchNorm2d(ch_out),
			nn.ReLU(inplace=True)
        )

    def forward(self,x):
        x = self.up(x)
        return x
        
# 注意力门的功能是利用当前解码器语义特征对对应的编码器跳连进行空间筛选，而不是直接计算最终分割结果。两个输入分别称为g和x，它们需要处于同一空间尺度，但原始通道数允许不同。两个一乘一卷积分支把输入投影到共同的中间通道空间，归一化后相加并通过ReLU形成联合响应，再将其压缩成单通道注意力图并用Sigmoid限制到零与一之间。注意力图广播乘到原始跳连特征，既保持跳连通道数，又能让网络根据上下文调整不同位置的贡献。注意该权重不是逐类别概率，也不是可以直接解释为器官出现概率的标注。
class Attention_block(nn.Module):
    def __init__(self,F_g,F_l,F_int):
        super(Attention_block,self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(F_int)
            )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self,g,x):
        # 解码器信号g经过一乘一卷积和批归一化得到中间表示g1。这里一乘一卷积只对每个空间位置上的通道做线性组合，不改变高宽，也不会像三乘三卷积那样直接混合相邻像素。其目的在于把深层语义投影到与跳连分支相同的中间通道维度，从而允许下一步执行逐元素相加。若两个输入高宽不匹配，即使通道数已对齐也无法正常相加，因此前面的Up模块和编码器下采样比例必须相互对应。该投影参数会通过注意力门及后续损失获得梯度，但并不意味着每个输出位置都一定对应解剖结构；其意义需要用真实数据和消融实验验证。
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1+x1)
        psi = self.psi(psi)

        # 使用逐位置乘法完成注意力门的实际筛选。输入跳连x的形状通常为批大小乘通道数乘高乘宽，psi形状为批大小乘一乘高乘宽，PyTorch广播机制将同一个空间系数作用到该位置的所有通道。这样可以压低不重要位置的激活，并保留相对重要的区域，但Sigmoid输出小于一意味着此处主要执行衰减而非直接增大原始幅度。注意力门前面的卷积参数可以通过这个乘法的梯度接受训练。输出仍然是连续特征张量而不是二值掩膜，因此不能将门控图直接当作分割结果，也不应在此处增加阈值化，否则会改变原作者计算图和优化机制。
        return x*psi

# 通道注意力用于判断不同特征通道在当前样本中应当具有何种相对贡献。首先通过全局平均池化描述每个通道在整幅特征图上的整体响应，同时使用全局最大池化描述最强局部响应，然后让两个统计量经过共享的一乘一卷积、ReLU和一乘一卷积所构成的瓶颈映射。两条分支的输出相加再通过Sigmoid，形成每个样本每个通道一个系数，之后由外部CASCADE前向传播负责与输入特征相乘。这里参数名ratio虽然存在，实际作者代码固定采用十六作为压缩因子；为了保持复现忠实性不改变这一行为。通道注意力并不能直接指示一个通道对应哪个具体器官。
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1   = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out) 

# 空间注意力将通道维度上的平均值和最大值作为两张统计图，再沿通道维拼接，利用卷积产生单通道空间权重。相比通道注意力对整张特征图产生通道级系数，它关注不同空间位置的相对贡献。原作者CASCADE仅创建一个SpatialAttention实例并在四个解码阶段重复调用，因此这四个阶段共享该卷积核参数，不能在计算参数量时按四套独立权重统计。尽管不同阶段空间分辨率不同，输入到卷积的统计图始终只有两个通道，因此共享是可行的。是否能准确聚焦细小器官、边缘或困难像素需要真实消融实验支持，不能只凭模块名称宣称提升。
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)    

# 级联注意力解码器负责将编码器四级输出从低空间分辨率逐步恢复为高空间分辨率。channels按从深到浅的顺序给出，PVT变体默认使用五百一十二、三百二十、一百二十八、六十四；混合CNN-ViT变体另用七百六十八、五百一十二、二百五十六、六十四。构造阶段定义卷积细化、上采样、注意力门和通道空间注意力模块，前向阶段才会真正执行这些操作。四级输出都需要保留，因为网络包装类会分别产生预测头，并在训练期间提供深监督。该解码器不包含最终分类损失、不读取数据文件、不创建优化器，因此应将模型结构和训练协议分别理解与审计。
class CASCADE(nn.Module):
    def __init__(self, channels=[512,320,128,64]):
        super(CASCADE,self).__init__()
        
        self.Conv_1x1 = nn.Conv2d(channels[0],channels[0],kernel_size=1,stride=1,padding=0)
        self.ConvBlock4 = conv_block(ch_in=channels[0], ch_out=channels[0])
	
        self.Up3 = up_conv(ch_in=channels[0],ch_out=channels[1])
        self.AG3 = Attention_block(F_g=channels[1],F_l=channels[1],F_int=channels[2])
        self.ConvBlock3 = conv_block(ch_in=2*channels[1], ch_out=channels[1])

        self.Up2 = up_conv(ch_in=channels[1],ch_out=channels[2])
        self.AG2 = Attention_block(F_g=channels[2],F_l=channels[2],F_int=channels[3])
        self.ConvBlock2 = conv_block(ch_in=2*channels[2], ch_out=channels[2])
        
        self.Up1 = up_conv(ch_in=channels[2],ch_out=channels[3])
        self.AG1 = Attention_block(F_g=channels[3],F_l=channels[3],F_int=32)
        self.ConvBlock1 = conv_block(ch_in=2*channels[3], ch_out=channels[3])
        
        self.CA4 = ChannelAttention(channels[0])
        self.CA3 = ChannelAttention(2*channels[1])
        self.CA2 = ChannelAttention(2*channels[2])
        self.CA1 = ChannelAttention(2*channels[3])
        
        self.SA = SpatialAttention()
      
    def forward(self,x, skips):
    
        # 第一级解码从编码器最深层的特征开始。在PVT二百二十四输入的默认情况下，这个张量预计为批大小乘五百一十二乘七乘七。这里的一乘一卷积将最深层编码器表示映射到同样数量的解码通道，不改变空间大小，作用是提供可训练的通道重组，为后续通道注意力、空间注意力和双卷积细化准备特征。虽然输入输出通道数相同，该操作并非恒等映射，权重和偏置会在训练时更新。这里没有直接拼接浅层跳连，因为最深层自身已经是起始解码特征；后面三个阶段才逐步引入更浅的编码器特征。实际维度应通过模型前向钩子验证。
        d4 = self.Conv_1x1(x)
        
        # CAM4
        d4 = self.CA4(d4)*d4
        d4 = self.SA(d4)*d4 
        d4 = self.ConvBlock4(d4)
        
        # upconv3
        d3 = self.Up3(d4)
        
        # AG3
        x3 = self.AG3(g=d3,x=skips[0])
        
        # Concat 3
        # 此处将经过注意力门筛选的编码器跳连与上采样得到的解码器表示沿通道维拼接，而不是求和或相乘。两张特征图的批大小和空间高宽必须相同；如果两者均为三百二十通道，拼接后就是六百四十通道，十四乘十四的空间尺寸保持不变。拼接能保留两个来源的独立通道信息，但也增加后续计算量，因此紧接着的通道注意力必须按双倍通道数构造，卷积块则负责重新压缩到目标通道数。改变为加法融合需要重新设计后续输入通道并属于新的模型改造，不应在复现分支中私自替换。该阶段不输出最终标签，只向下一尺度传递解码特征。
        d3 = torch.cat((x3,d3),dim=1)
        
        # CAM3
        d3 = self.CA3(d3)*d3
        d3 = self.SA(d3)*d3        
        d3 = self.ConvBlock3(d3)
        
        # upconv2
        d2 = self.Up2(d3)
        
        # AG2
        x2 = self.AG2(g=d2,x=skips[1])
        
        # Concat 2
        d2 = torch.cat((x2,d2),dim=1)
        
        # CAM2
        d2 = self.CA2(d2)*d2
        d2 = self.SA(d2)*d2
        d2 = self.ConvBlock2(d2)
        
        # upconv1
        d1 = self.Up1(d2)
        
        # AG1
        x1 = self.AG1(g=d1,x=skips[2])
        
        # Concat 1
        d1 = torch.cat((x1,d1),dim=1)
        
        # CAM1
        d1 = self.CA1(d1)*d1
        d1 = self.SA(d1)*d1
        d1 = self.ConvBlock1(d1)
        # 解码器返回四个不同空间尺度的连续特征，而不是仅返回最终高分辨率特征。返回顺序固定为从深层到浅层，调用者必须与四个预测头的输入通道顺序对应。PVT二百二十四输入时预计分别对应七、十四、二十八、五十六的正方形空间尺寸，通道数分别为五百一十二、三百二十、一百二十八和六十四。后续各预测头先映射到类别数，再插值至网络输入分辨率。四头深监督能够为多个解码阶段提供直接梯度路径，同时测试端依照原作者将四头Logits相加，而不是只使用最后一头。这个返回顺序既影响训练损失，也影响推理时的输出聚合，不可任意交换。
        return d4, d3, d2, d1


