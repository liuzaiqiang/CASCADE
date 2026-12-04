# 导入 math，使后续代码可以访问对应库的接口。
import math

# 从 os.path 引入 join as pjoin，供本文件的vit_seg_modeling_resnet_skip.py逻辑调用。
from os.path import join as pjoin
# 从 collections 引入 OrderedDict，供本文件的vit_seg_modeling_resnet_skip.py逻辑调用。
from collections import OrderedDict

# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn as nn，使后续代码可以访问对应库的接口。
import torch.nn as nn
# 导入 torch.nn.functional as F，使后续代码可以访问对应库的接口。
import torch.nn.functional as F


# 定义 np2th 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW."""
    # 检查条件 conv；仅条件成立时进入下方分支，否则继续检查后续分支。
    if conv:
        # 设置weights（weights）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        weights = weights.transpose([3, 2, 0, 1])
    # 结束当前函数并将 torch.from_numpy(weights) 返回调用者，作为后续计算或判断的输入。
    return torch.from_numpy(weights)


# 定义 StdConv2d 类，继承 nn.Conv2d；将相关状态与操作封装为可复用对象。
class StdConv2d(nn.Conv2d):

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x):
        # 设置空间宽度（w）：计算或取得 self.weight，供当前 forward 中的后续语句使用。
        w = self.weight
        # 设置v, m（v, m）：计算或取得 torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)，供当前 forward 中的后续语句使用。
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        # 设置空间宽度（w）：计算或取得 (w - m) / torch.sqrt(v + 1e-5)，供当前 forward 中的后续语句使用。
        w = (w - m) / torch.sqrt(v + 1e-5)
        # 结束当前函数并将 F.conv2d(x, w, self.bias, self.stride, self.padding, 返回调用者，作为后续计算或判断的输入。
        return F.conv2d(x, w, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


# 定义 conv3x3 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    # 结束当前函数并将 StdConv2d(cin, cout, kernel_size=3, stride=stride, 返回调用者，作为后续计算或判断的输入。
    return StdConv2d(cin, cout, kernel_size=3, stride=stride,
                     # 设置padding（padding）：计算或取得 1, bias=bias, groups=groups)，供当前 conv3x3 中的后续语句使用。
                     padding=1, bias=bias, groups=groups)


# 定义 conv1x1 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def conv1x1(cin, cout, stride=1, bias=False):
    # 结束当前函数并将 StdConv2d(cin, cout, kernel_size=1, stride=stride, 返回调用者，作为后续计算或判断的输入。
    return StdConv2d(cin, cout, kernel_size=1, stride=stride,
                     # 设置padding（padding）：计算或取得 0, bias=bias)，供当前 conv1x1 中的后续语句使用。
                     padding=0, bias=bias)


# 定义 PreActBottleneck 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class PreActBottleneck(nn.Module):
    """Pre-activation (v2) bottleneck block.
    """

    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, cin, cout=None, cmid=None, stride=1):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super().__init__()
        # 设置cout（cout）：计算或取得 cout or cin，供当前 __init__ 中的后续语句使用。
        cout = cout or cin
        # 设置cmid（cmid）：计算或取得 cmid or cout//4，供当前 __init__ 中的后续语句使用。
        cmid = cmid or cout//4

        # 设置self.gn1（self.gn1）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        # 设置self.conv1（self.conv1）：计算或取得 conv1x1(cin, cmid, bias=False)，供当前 __init__ 中的后续语句使用。
        self.conv1 = conv1x1(cin, cmid, bias=False)
        # 设置self.gn2（self.gn2）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        # 设置self.conv2（self.conv2）：计算或取得 conv3x3(cmid, cmid, stride, bias=False) # Original code has it on conv1!!，供当前 __init__ 中的后续语句使用。
        self.conv2 = conv3x3(cmid, cmid, stride, bias=False)  # Original code has it on conv1!!
        # 设置self.gn3（self.gn3）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        # 设置self.conv3（self.conv3）：计算或取得 conv1x1(cmid, cout, bias=False)，供当前 __init__ 中的后续语句使用。
        self.conv3 = conv1x1(cmid, cout, bias=False)
        # 设置self.relu（self.relu）：构造指定的激活、正则化或恒等操作，具体行为由对应PyTorch模块决定。
        self.relu = nn.ReLU(inplace=True)

        # 检查条件 (stride != 1 or cin != cout)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if (stride != 1 or cin != cout):
            # Projection also with pre-activation according to paper.
            # 设置self.downsample（self.downsample）：计算或取得 conv1x1(cin, cout, stride, bias=False)，供当前 __init__ 中的后续语句使用。
            self.downsample = conv1x1(cin, cout, stride, bias=False)
            # 设置self.gn_proj（self.gn_proj）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
            self.gn_proj = nn.GroupNorm(cout, cout)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x):

        # Residual branch
        # 设置residual（residual）：计算或取得 x，供当前 forward 中的后续语句使用。
        residual = x
        # 检查条件 hasattr(self, 'downsample')；仅条件成立时进入下方分支，否则继续检查后续分支。
        if hasattr(self, 'downsample'):
            # 设置residual（residual）：计算或取得 self.downsample(x)，供当前 forward 中的后续语句使用。
            residual = self.downsample(x)
            # 设置residual（residual）：计算或取得 self.gn_proj(residual)，供当前 forward 中的后续语句使用。
            residual = self.gn_proj(residual)

        # Unit's branch
        # 设置输出特征/标签（y）：计算或取得 self.relu(self.gn1(self.conv1(x)))，供当前 forward 中的后续语句使用。
        y = self.relu(self.gn1(self.conv1(x)))
        # 设置输出特征/标签（y）：计算或取得 self.relu(self.gn2(self.conv2(y)))，供当前 forward 中的后续语句使用。
        y = self.relu(self.gn2(self.conv2(y)))
        # 设置输出特征/标签（y）：计算或取得 self.gn3(self.conv3(y))，供当前 forward 中的后续语句使用。
        y = self.gn3(self.conv3(y))

        # 设置输出特征/标签（y）：计算或取得 self.relu(residual + y)，供当前 forward 中的后续语句使用。
        y = self.relu(residual + y)
        # 结束当前函数并将 y 返回调用者，作为后续计算或判断的输入。
        return y

    # 定义 load_from 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def load_from(self, weights, n_block, n_unit):
        # 设置conv1_weight（conv1_weight）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "conv1/kernel")], conv=True)，供当前 load_from 中的后续语句使用。
        conv1_weight = np2th(weights[pjoin(n_block, n_unit, "conv1/kernel")], conv=True)
        # 设置conv2_weight（conv2_weight）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "conv2/kernel")], conv=True)，供当前 load_from 中的后续语句使用。
        conv2_weight = np2th(weights[pjoin(n_block, n_unit, "conv2/kernel")], conv=True)
        # 设置conv3_weight（conv3_weight）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "conv3/kernel")], conv=True)，供当前 load_from 中的后续语句使用。
        conv3_weight = np2th(weights[pjoin(n_block, n_unit, "conv3/kernel")], conv=True)

        # 设置gn1_weight（gn1_weight）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "gn1/scale")])，供当前 load_from 中的后续语句使用。
        gn1_weight = np2th(weights[pjoin(n_block, n_unit, "gn1/scale")])
        # 设置gn1_bias（gn1_bias）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "gn1/bias")])，供当前 load_from 中的后续语句使用。
        gn1_bias = np2th(weights[pjoin(n_block, n_unit, "gn1/bias")])

        # 设置gn2_weight（gn2_weight）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "gn2/scale")])，供当前 load_from 中的后续语句使用。
        gn2_weight = np2th(weights[pjoin(n_block, n_unit, "gn2/scale")])
        # 设置gn2_bias（gn2_bias）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "gn2/bias")])，供当前 load_from 中的后续语句使用。
        gn2_bias = np2th(weights[pjoin(n_block, n_unit, "gn2/bias")])

        # 设置gn3_weight（gn3_weight）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "gn3/scale")])，供当前 load_from 中的后续语句使用。
        gn3_weight = np2th(weights[pjoin(n_block, n_unit, "gn3/scale")])
        # 设置gn3_bias（gn3_bias）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "gn3/bias")])，供当前 load_from 中的后续语句使用。
        gn3_bias = np2th(weights[pjoin(n_block, n_unit, "gn3/bias")])

        # 调用 self.conv1.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.conv1.weight.copy_(conv1_weight)
        # 调用 self.conv2.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.conv2.weight.copy_(conv2_weight)
        # 调用 self.conv3.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.conv3.weight.copy_(conv3_weight)

        # 调用 self.gn1.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.gn1.weight.copy_(gn1_weight.view(-1))
        # 调用 self.gn1.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.gn1.bias.copy_(gn1_bias.view(-1))

        # 调用 self.gn2.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.gn2.weight.copy_(gn2_weight.view(-1))
        # 调用 self.gn2.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.gn2.bias.copy_(gn2_bias.view(-1))

        # 调用 self.gn3.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.gn3.weight.copy_(gn3_weight.view(-1))
        # 调用 self.gn3.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
        self.gn3.bias.copy_(gn3_bias.view(-1))

        # 检查条件 hasattr(self, 'downsample')；仅条件成立时进入下方分支，否则继续检查后续分支。
        if hasattr(self, 'downsample'):
            # 设置proj_conv_weight（proj_conv_weight）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "conv_proj/kernel")], conv=True)，供当前 load_from 中的后续语句使用。
            proj_conv_weight = np2th(weights[pjoin(n_block, n_unit, "conv_proj/kernel")], conv=True)
            # 设置proj_gn_weight（proj_gn_weight）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "gn_proj/scale")])，供当前 load_from 中的后续语句使用。
            proj_gn_weight = np2th(weights[pjoin(n_block, n_unit, "gn_proj/scale")])
            # 设置proj_gn_bias（proj_gn_bias）：计算或取得 np2th(weights[pjoin(n_block, n_unit, "gn_proj/bias")])，供当前 load_from 中的后续语句使用。
            proj_gn_bias = np2th(weights[pjoin(n_block, n_unit, "gn_proj/bias")])

            # 调用 self.downsample.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.downsample.weight.copy_(proj_conv_weight)
            # 调用 self.gn_proj.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.gn_proj.weight.copy_(proj_gn_weight.view(-1))
            # 调用 self.gn_proj.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.gn_proj.bias.copy_(proj_gn_bias.view(-1))

# 定义 ResNetV2 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class ResNetV2(nn.Module):
    """Implementation of Pre-activation (v2) ResNet mode."""

    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, block_units, width_factor):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super().__init__()
        # 设置width（width）：计算或取得 int(64 * width_factor)，供当前 __init__ 中的后续语句使用。
        width = int(64 * width_factor)
        # 设置self.width（self.width）：计算或取得 width，供当前 __init__ 中的后续语句使用。
        self.width = width

        # 设置self.root（self.root）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.root = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(3, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
            # ('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=0))
        ]))

        # 设置self.body（self.body）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width, cout=width*4, cmid=width))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*4, cout=width*4, cmid=width)) for i in range(2, block_units[0] + 1)],
                ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width*4, cout=width*8, cmid=width*2, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*8, cout=width*8, cmid=width*2)) for i in range(2, block_units[1] + 1)],
                ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width*8, cout=width*16, cmid=width*4, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*16, cout=width*16, cmid=width*4)) for i in range(2, block_units[2] + 1)],
                ))),
        ]))

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x):
        # 设置编码器多尺度特征（features）：计算或取得 []，供当前 forward 中的后续语句使用。
        features = []
        # 设置b, c, in_size, _（b, c, in_size, _）：计算或取得 x.size()，供当前 forward 中的后续语句使用。
        b, c, in_size, _ = x.size()
        # 设置当前特征张量（x）：计算或取得 self.root(x)，供当前 forward 中的后续语句使用。
        x = self.root(x)
        # 将本次结果追加到 features，保留现有列表记录供后续汇总。
        features.append(x)
        # 设置当前特征张量（x）：计算或取得 nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(x)，供当前 forward 中的后续语句使用。
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(x)
        # 遍历 range(len(self.body)-1)，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(len(self.body)-1):
            # 设置当前特征张量（x）：计算或取得 self.body[i](x)，供当前 forward 中的后续语句使用。
            x = self.body[i](x)
            # 设置right_size（right_size）：计算或取得 int(in_size / 4 / (i+1))，供当前 forward 中的后续语句使用。
            right_size = int(in_size / 4 / (i+1))
            # 检查条件 x.size()[2] != right_size；仅条件成立时进入下方分支，否则继续检查后续分支。
            if x.size()[2] != right_size:
                # 设置pad（pad）：计算或取得 right_size - x.size()[2]，供当前 forward 中的后续语句使用。
                pad = right_size - x.size()[2]
                # 断言 pad < 3 and pad > 0, "x {} should {}".format(x.size(), right_size)；不满足时立即报错，防止错误配置或张量继续传播。
                assert pad < 3 and pad > 0, "x {} should {}".format(x.size(), right_size)
                # 设置feat（feat）：计算或取得 torch.zeros((b, x.size()[1], right_size, right_size), device=x.device)，供当前 forward 中的后续语句使用。
                feat = torch.zeros((b, x.size()[1], right_size, right_size), device=x.device)
                feat[:, :, 0:x.size()[2], 0:x.size()[3]] = x[:]
            # 上述条件不成立时执行此备用分支。
            else:
                # 设置feat（feat）：计算或取得 x，供当前 forward 中的后续语句使用。
                feat = x
            # 将本次结果追加到 features，保留现有列表记录供后续汇总。
            features.append(feat)
        # 设置当前特征张量（x）：计算或取得 self.body[-1](x)，供当前 forward 中的后续语句使用。
        x = self.body[-1](x)
        # 结束当前函数并将 x, features[::-1] 返回调用者，作为后续计算或判断的输入。
        return x, features[::-1]
