# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn as nn，使后续代码可以访问对应库的接口。
import torch.nn as nn
# 导入 torch.nn.functional as F，使后续代码可以访问对应库的接口。
import torch.nn.functional as F
# 从 functools 引入 partial，供本文件的pvtv2.py逻辑调用。
from functools import partial

# 从 timm.models.layers 引入 DropPath, to_2tuple, trunc_normal_，供本文件的pvtv2.py逻辑调用。
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
# 从 timm.models.registry 引入 register_model，供本文件的pvtv2.py逻辑调用。
from timm.models.registry import register_model
# 从 timm.models.vision_transformer 引入 _cfg，供本文件的pvtv2.py逻辑调用。
from timm.models.vision_transformer import _cfg
# 从 timm.models.registry 引入 register_model，供本文件的pvtv2.py逻辑调用。
from timm.models.registry import register_model

# 导入 math，使后续代码可以访问对应库的接口。
import math


# 定义 Mlp 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Mlp(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super().__init__()
        # 设置out_features（out_features）：计算或取得 out_features or in_features，供当前 __init__ 中的后续语句使用。
        out_features = out_features or in_features
        # 设置hidden_features（hidden_features）：计算或取得 hidden_features or in_features，供当前 __init__ 中的后续语句使用。
        hidden_features = hidden_features or in_features
        # 设置self.fc1（self.fc1）：创建线性映射，将最后一维投影到指定特征维度。
        self.fc1 = nn.Linear(in_features, hidden_features)
        # 设置self.dwconv（self.dwconv）：计算或取得 DWConv(hidden_features)，供当前 __init__ 中的后续语句使用。
        self.dwconv = DWConv(hidden_features)
        # 设置self.act（self.act）：计算或取得 act_layer()，供当前 __init__ 中的后续语句使用。
        self.act = act_layer()
        # 设置self.fc2（self.fc2）：创建线性映射，将最后一维投影到指定特征维度。
        self.fc2 = nn.Linear(hidden_features, out_features)
        # 设置self.drop（self.drop）：构造指定的激活、正则化或恒等操作，具体行为由对应PyTorch模块决定。
        self.drop = nn.Dropout(drop)

        # 调用 self.apply，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self.apply(self._init_weights)

    # 定义 _init_weights 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def _init_weights(self, m):
        # 检查条件 isinstance(m, nn.Linear)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if isinstance(m, nn.Linear):
            # 调用 trunc_normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            trunc_normal_(m.weight, std=.02)
            # 检查条件 isinstance(m, nn.Linear) and m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if isinstance(m, nn.Linear) and m.bias is not None:
                # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                nn.init.constant_(m.bias, 0)
        # 检查条件 isinstance(m, nn.LayerNorm)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.LayerNorm):
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.bias, 0)
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.weight, 1.0)
        # 检查条件 isinstance(m, nn.Conv2d)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.Conv2d):
            # 设置fan_out（fan_out）：计算或取得 m.kernel_size[0] * m.kernel_size[1] * m.out_channels，供当前 _init_weights 中的后续语句使用。
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            # 调用 m.weight.data.normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            # 检查条件 m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if m.bias is not None:
                # 调用 m.bias.data.zero_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                m.bias.data.zero_()

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x, H, W):
        # 设置当前特征张量（x）：计算或取得 self.fc1(x)，供当前 forward 中的后续语句使用。
        x = self.fc1(x)
        # 设置当前特征张量（x）：计算或取得 self.dwconv(x, H, W)，供当前 forward 中的后续语句使用。
        x = self.dwconv(x, H, W)
        # 设置当前特征张量（x）：计算或取得 self.act(x)，供当前 forward 中的后续语句使用。
        x = self.act(x)
        # 设置当前特征张量（x）：计算或取得 self.drop(x)，供当前 forward 中的后续语句使用。
        x = self.drop(x)
        # 设置当前特征张量（x）：计算或取得 self.fc2(x)，供当前 forward 中的后续语句使用。
        x = self.fc2(x)
        # 设置当前特征张量（x）：计算或取得 self.drop(x)，供当前 forward 中的后续语句使用。
        x = self.drop(x)
        # 结束当前函数并将 x 返回调用者，作为后续计算或判断的输入。
        return x


# 定义 Attention 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Attention(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super().__init__()
        # 断言 dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."；不满足时立即报错，防止错误配置或张量继续传播。
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        # 设置self.dim（self.dim）：计算或取得 dim，供当前 __init__ 中的后续语句使用。
        self.dim = dim
        # 设置self.num_heads（self.num_heads）：计算或取得 num_heads，供当前 __init__ 中的后续语句使用。
        self.num_heads = num_heads
        # 设置head_dim（head_dim）：计算或取得 dim // num_heads，供当前 __init__ 中的后续语句使用。
        head_dim = dim // num_heads
        # 设置self.scale（self.scale）：计算或取得 qk_scale or head_dim ** -0.5，供当前 __init__ 中的后续语句使用。
        self.scale = qk_scale or head_dim ** -0.5

        # 设置self.q（self.q）：创建线性映射，将最后一维投影到指定特征维度。
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        # 设置self.kv（self.kv）：创建线性映射，将最后一维投影到指定特征维度。
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        # 设置self.attn_drop（self.attn_drop）：构造指定的激活、正则化或恒等操作，具体行为由对应PyTorch模块决定。
        self.attn_drop = nn.Dropout(attn_drop)
        # 设置self.proj（self.proj）：创建线性映射，将最后一维投影到指定特征维度。
        self.proj = nn.Linear(dim, dim)
        # 设置self.proj_drop（self.proj_drop）：构造指定的激活、正则化或恒等操作，具体行为由对应PyTorch模块决定。
        self.proj_drop = nn.Dropout(proj_drop)

        # 设置self.sr_ratio（self.sr_ratio）：计算或取得 sr_ratio，供当前 __init__ 中的后续语句使用。
        self.sr_ratio = sr_ratio
        # 检查条件 sr_ratio > 1；仅条件成立时进入下方分支，否则继续检查后续分支。
        if sr_ratio > 1:
            # 设置self.sr（self.sr）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            # 设置self.norm（self.norm）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
            self.norm = nn.LayerNorm(dim)

        # 调用 self.apply，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self.apply(self._init_weights)

    # 定义 _init_weights 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def _init_weights(self, m):
        # 检查条件 isinstance(m, nn.Linear)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if isinstance(m, nn.Linear):
            # 调用 trunc_normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            trunc_normal_(m.weight, std=.02)
            # 检查条件 isinstance(m, nn.Linear) and m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if isinstance(m, nn.Linear) and m.bias is not None:
                # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                nn.init.constant_(m.bias, 0)
        # 检查条件 isinstance(m, nn.LayerNorm)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.LayerNorm):
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.bias, 0)
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.weight, 1.0)
        # 检查条件 isinstance(m, nn.Conv2d)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.Conv2d):
            # 设置fan_out（fan_out）：计算或取得 m.kernel_size[0] * m.kernel_size[1] * m.out_channels，供当前 _init_weights 中的后续语句使用。
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            # 调用 m.weight.data.normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            # 检查条件 m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if m.bias is not None:
                # 调用 m.bias.data.zero_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                m.bias.data.zero_()

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x, H, W):
        # 设置B, N, C（B, N, C）：计算或取得 x.shape，供当前 forward 中的后续语句使用。
        B, N, C = x.shape
        # 设置q（q）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        # 检查条件 self.sr_ratio > 1；仅条件成立时进入下方分支，否则继续检查后续分支。
        if self.sr_ratio > 1:
            # 设置x_（x_）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            # 设置x_（x_）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            # 设置x_（x_）：计算或取得 self.norm(x_)，供当前 forward 中的后续语句使用。
            x_ = self.norm(x_)
            # 设置kv（kv）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # 上述条件不成立时执行此备用分支。
        else:
            # 设置kv（kv）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # 设置k, v（k, v）：计算或取得 kv[0], kv[1]，供当前 forward 中的后续语句使用。
        k, v = kv[0], kv[1]

        # 设置注意力权重（attn）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # 设置注意力权重（attn）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
        attn = attn.softmax(dim=-1)
        # 设置注意力权重（attn）：计算或取得 self.attn_drop(attn)，供当前 forward 中的后续语句使用。
        attn = self.attn_drop(attn)

        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # 设置当前特征张量（x）：计算或取得 self.proj(x)，供当前 forward 中的后续语句使用。
        x = self.proj(x)
        # 设置当前特征张量（x）：计算或取得 self.proj_drop(x)，供当前 forward 中的后续语句使用。
        x = self.proj_drop(x)

        # 结束当前函数并将 x 返回调用者，作为后续计算或判断的输入。
        return x


# 定义 Block 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Block(nn.Module):

    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 # 设置drop_path（drop_path）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super().__init__()
        # 设置self.norm1（self.norm1）：计算或取得 norm_layer(dim)，供当前 __init__ 中的后续语句使用。
        self.norm1 = norm_layer(dim)
        # 设置self.attn（self.attn）：计算或取得 Attention(，供当前 __init__ 中的后续语句使用。
        self.attn = Attention(
            dim,
            # 设置num_heads（num_heads）：计算或取得 num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,，供当前 __init__ 中的后续语句使用。
            num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            # 设置attn_drop（attn_drop）：计算或取得 attn_drop, proj_drop=drop, sr_ratio=sr_ratio)，供当前 __init__ 中的后续语句使用。
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        # 设置self.drop_path（self.drop_path）：构造指定的激活、正则化或恒等操作，具体行为由对应PyTorch模块决定。
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # 设置self.norm2（self.norm2）：计算或取得 norm_layer(dim)，供当前 __init__ 中的后续语句使用。
        self.norm2 = norm_layer(dim)
        # 设置mlp_hidden_dim（mlp_hidden_dim）：计算或取得 int(dim * mlp_ratio)，供当前 __init__ 中的后续语句使用。
        mlp_hidden_dim = int(dim * mlp_ratio)
        # 设置self.mlp（self.mlp）：计算或取得 Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)，供当前 __init__ 中的后续语句使用。
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # 调用 self.apply，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self.apply(self._init_weights)

    # 定义 _init_weights 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def _init_weights(self, m):
        # 检查条件 isinstance(m, nn.Linear)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if isinstance(m, nn.Linear):
            # 调用 trunc_normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            trunc_normal_(m.weight, std=.02)
            # 检查条件 isinstance(m, nn.Linear) and m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if isinstance(m, nn.Linear) and m.bias is not None:
                # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                nn.init.constant_(m.bias, 0)
        # 检查条件 isinstance(m, nn.LayerNorm)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.LayerNorm):
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.bias, 0)
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.weight, 1.0)
        # 检查条件 isinstance(m, nn.Conv2d)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.Conv2d):
            # 设置fan_out（fan_out）：计算或取得 m.kernel_size[0] * m.kernel_size[1] * m.out_channels，供当前 _init_weights 中的后续语句使用。
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            # 调用 m.weight.data.normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            # 检查条件 m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if m.bias is not None:
                # 调用 m.bias.data.zero_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                m.bias.data.zero_()

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x, H, W):
        # 设置当前特征张量（x）：计算或取得 x + self.drop_path(self.attn(self.norm1(x), H, W))，供当前 forward 中的后续语句使用。
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        # 设置当前特征张量（x）：计算或取得 x + self.drop_path(self.mlp(self.norm2(x), H, W))，供当前 forward 中的后续语句使用。
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))

        # 结束当前函数并将 x 返回调用者，作为后续计算或判断的输入。
        return x


# 定义 OverlapPatchEmbed 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class OverlapPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super().__init__()
        # 设置网络输入边长（img_size）：计算或取得 to_2tuple(img_size)，供当前 __init__ 中的后续语句使用。
        img_size = to_2tuple(img_size)
        # 设置patch_size（patch_size）：计算或取得 to_2tuple(patch_size)，供当前 __init__ 中的后续语句使用。
        patch_size = to_2tuple(patch_size)

        # 设置self.img_size（self.img_size）：计算或取得 img_size，供当前 __init__ 中的后续语句使用。
        self.img_size = img_size
        # 设置self.patch_size（self.patch_size）：计算或取得 patch_size，供当前 __init__ 中的后续语句使用。
        self.patch_size = patch_size
        # 设置self.H, self.W（self.H, self.W）：计算或取得 img_size[0] // patch_size[0], img_size[1] // patch_size[1]，供当前 __init__ 中的后续语句使用。
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        # 设置self.num_patches（self.num_patches）：计算或取得 self.H * self.W，供当前 __init__ 中的后续语句使用。
        self.num_patches = self.H * self.W
        # 设置self.proj（self.proj）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              # 设置padding（padding）：计算或取得 (patch_size[0] // 2, patch_size[1] // 2))，供当前 __init__ 中的后续语句使用。
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        # 设置self.norm（self.norm）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
        self.norm = nn.LayerNorm(embed_dim)

        # 调用 self.apply，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self.apply(self._init_weights)

    # 定义 _init_weights 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def _init_weights(self, m):
        # 检查条件 isinstance(m, nn.Linear)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if isinstance(m, nn.Linear):
            # 调用 trunc_normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            trunc_normal_(m.weight, std=.02)
            # 检查条件 isinstance(m, nn.Linear) and m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if isinstance(m, nn.Linear) and m.bias is not None:
                # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                nn.init.constant_(m.bias, 0)
        # 检查条件 isinstance(m, nn.LayerNorm)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.LayerNorm):
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.bias, 0)
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.weight, 1.0)
        # 检查条件 isinstance(m, nn.Conv2d)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.Conv2d):
            # 设置fan_out（fan_out）：计算或取得 m.kernel_size[0] * m.kernel_size[1] * m.out_channels，供当前 _init_weights 中的后续语句使用。
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            # 调用 m.weight.data.normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            # 检查条件 m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if m.bias is not None:
                # 调用 m.bias.data.zero_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                m.bias.data.zero_()

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x):
        # 设置当前特征张量（x）：计算或取得 self.proj(x)，供当前 forward 中的后续语句使用。
        x = self.proj(x)
        # 设置_, _, H, W（_, _, H, W）：计算或取得 x.shape，供当前 forward 中的后续语句使用。
        _, _, H, W = x.shape
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.flatten(2).transpose(1, 2)
        # 设置当前特征张量（x）：计算或取得 self.norm(x)，供当前 forward 中的后续语句使用。
        x = self.norm(x)

        # 结束当前函数并将 x, H, W 返回调用者，作为后续计算或判断的输入。
        return x, H, W


# 定义 PyramidVisionTransformerImpr 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class PyramidVisionTransformerImpr(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dims=[64, 128, 256, 512],
                 # 设置num_heads（num_heads）：计算或取得 [1, 2, 4, 8], mlp_ratios=[4, 4, 4, 4], qkv_bias=False, qk_scale=None, drop_rate=0.,，供当前 __init__ 中的后续语句使用。
                 num_heads=[1, 2, 4, 8], mlp_ratios=[4, 4, 4, 4], qkv_bias=False, qk_scale=None, drop_rate=0.,
                 # 设置attn_drop_rate（attn_drop_rate）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 # 设置depths（depths）：计算或取得 [3, 4, 6, 3], sr_ratios=[8, 4, 2, 1]):，供当前 __init__ 中的后续语句使用。
                 depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1]):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super().__init__()
        # 设置self.num_classes（self.num_classes）：计算或取得 num_classes，供当前 __init__ 中的后续语句使用。
        self.num_classes = num_classes
        # 设置self.depths（self.depths）：计算或取得 depths，供当前 __init__ 中的后续语句使用。
        self.depths = depths

        # patch_embed
        # 设置self.patch_embed1（self.patch_embed1）：计算或取得 OverlapPatchEmbed(img_size=img_size, patch_size=7, stride=4, in_chans=in_chans,，供当前 __init__ 中的后续语句使用。
        self.patch_embed1 = OverlapPatchEmbed(img_size=img_size, patch_size=7, stride=4, in_chans=in_chans,
                                              # 设置embed_dim（embed_dim）：计算或取得 embed_dims[0])，供当前 __init__ 中的后续语句使用。
                                              embed_dim=embed_dims[0])
        # 设置self.patch_embed2（self.patch_embed2）：计算或取得 OverlapPatchEmbed(img_size=img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0],，供当前 __init__ 中的后续语句使用。
        self.patch_embed2 = OverlapPatchEmbed(img_size=img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0],
                                              # 设置embed_dim（embed_dim）：计算或取得 embed_dims[1])，供当前 __init__ 中的后续语句使用。
                                              embed_dim=embed_dims[1])
        # 设置self.patch_embed3（self.patch_embed3）：计算或取得 OverlapPatchEmbed(img_size=img_size // 8, patch_size=3, stride=2, in_chans=embed_dims[1],，供当前 __init__ 中的后续语句使用。
        self.patch_embed3 = OverlapPatchEmbed(img_size=img_size // 8, patch_size=3, stride=2, in_chans=embed_dims[1],
                                              # 设置embed_dim（embed_dim）：计算或取得 embed_dims[2])，供当前 __init__ 中的后续语句使用。
                                              embed_dim=embed_dims[2])
        # 设置self.patch_embed4（self.patch_embed4）：计算或取得 OverlapPatchEmbed(img_size=img_size // 16, patch_size=3, stride=2, in_chans=embed_dims[2],，供当前 __init__ 中的后续语句使用。
        self.patch_embed4 = OverlapPatchEmbed(img_size=img_size // 16, patch_size=3, stride=2, in_chans=embed_dims[2],
                                              # 设置embed_dim（embed_dim）：计算或取得 embed_dims[3])，供当前 __init__ 中的后续语句使用。
                                              embed_dim=embed_dims[3])

        # transformer encoder
        # 设置dpr（dpr）：计算或取得 [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] # stochastic depth decay rule，供当前 __init__ 中的后续语句使用。
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        # 设置cur（cur）：计算或取得 0，供当前 __init__ 中的后续语句使用。
        cur = 0
        # 设置self.block1（self.block1）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.block1 = nn.ModuleList([Block(
            # 设置dim（dim）：计算或取得 embed_dims[0], num_heads=num_heads[0], mlp_ratio=mlp_ratios[0], qkv_bias=qkv_bias, qk_scale=qk_scale,，供当前 __init__ 中的后续语句使用。
            dim=embed_dims[0], num_heads=num_heads[0], mlp_ratio=mlp_ratios[0], qkv_bias=qkv_bias, qk_scale=qk_scale,
            # 设置drop（drop）：计算或取得 drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,，供当前 __init__ 中的后续语句使用。
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            # 设置sr_ratio（sr_ratio）：计算或取得 sr_ratios[0])，供当前 __init__ 中的后续语句使用。
            sr_ratio=sr_ratios[0])
            for i in range(depths[0])])
        # 设置self.norm1（self.norm1）：计算或取得 norm_layer(embed_dims[0])，供当前 __init__ 中的后续语句使用。
        self.norm1 = norm_layer(embed_dims[0])

        # 更新cur（cur）：计算或取得 depths[0]，供当前 __init__ 中的后续语句使用。
        cur += depths[0]
        # 设置self.block2（self.block2）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.block2 = nn.ModuleList([Block(
            # 设置dim（dim）：计算或取得 embed_dims[1], num_heads=num_heads[1], mlp_ratio=mlp_ratios[1], qkv_bias=qkv_bias, qk_scale=qk_scale,，供当前 __init__ 中的后续语句使用。
            dim=embed_dims[1], num_heads=num_heads[1], mlp_ratio=mlp_ratios[1], qkv_bias=qkv_bias, qk_scale=qk_scale,
            # 设置drop（drop）：计算或取得 drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,，供当前 __init__ 中的后续语句使用。
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            # 设置sr_ratio（sr_ratio）：计算或取得 sr_ratios[1])，供当前 __init__ 中的后续语句使用。
            sr_ratio=sr_ratios[1])
            for i in range(depths[1])])
        # 设置self.norm2（self.norm2）：计算或取得 norm_layer(embed_dims[1])，供当前 __init__ 中的后续语句使用。
        self.norm2 = norm_layer(embed_dims[1])

        # 更新cur（cur）：计算或取得 depths[1]，供当前 __init__ 中的后续语句使用。
        cur += depths[1]
        # 设置self.block3（self.block3）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.block3 = nn.ModuleList([Block(
            # 设置dim（dim）：计算或取得 embed_dims[2], num_heads=num_heads[2], mlp_ratio=mlp_ratios[2], qkv_bias=qkv_bias, qk_scale=qk_scale,，供当前 __init__ 中的后续语句使用。
            dim=embed_dims[2], num_heads=num_heads[2], mlp_ratio=mlp_ratios[2], qkv_bias=qkv_bias, qk_scale=qk_scale,
            # 设置drop（drop）：计算或取得 drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,，供当前 __init__ 中的后续语句使用。
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            # 设置sr_ratio（sr_ratio）：计算或取得 sr_ratios[2])，供当前 __init__ 中的后续语句使用。
            sr_ratio=sr_ratios[2])
            for i in range(depths[2])])
        # 设置self.norm3（self.norm3）：计算或取得 norm_layer(embed_dims[2])，供当前 __init__ 中的后续语句使用。
        self.norm3 = norm_layer(embed_dims[2])

        # 更新cur（cur）：计算或取得 depths[2]，供当前 __init__ 中的后续语句使用。
        cur += depths[2]
        # 设置self.block4（self.block4）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.block4 = nn.ModuleList([Block(
            # 设置dim（dim）：计算或取得 embed_dims[3], num_heads=num_heads[3], mlp_ratio=mlp_ratios[3], qkv_bias=qkv_bias, qk_scale=qk_scale,，供当前 __init__ 中的后续语句使用。
            dim=embed_dims[3], num_heads=num_heads[3], mlp_ratio=mlp_ratios[3], qkv_bias=qkv_bias, qk_scale=qk_scale,
            # 设置drop（drop）：计算或取得 drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,，供当前 __init__ 中的后续语句使用。
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            # 设置sr_ratio（sr_ratio）：计算或取得 sr_ratios[3])，供当前 __init__ 中的后续语句使用。
            sr_ratio=sr_ratios[3])
            for i in range(depths[3])])
        # 设置self.norm4（self.norm4）：计算或取得 norm_layer(embed_dims[3])，供当前 __init__ 中的后续语句使用。
        self.norm4 = norm_layer(embed_dims[3])

        # classification head
        # self.head = nn.Linear(embed_dims[3], num_classes) if num_classes > 0 else nn.Identity()

        # 调用 self.apply，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self.apply(self._init_weights)

    # 定义 _init_weights 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def _init_weights(self, m):
        # 检查条件 isinstance(m, nn.Linear)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if isinstance(m, nn.Linear):
            # 调用 trunc_normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            trunc_normal_(m.weight, std=.02)
            # 检查条件 isinstance(m, nn.Linear) and m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if isinstance(m, nn.Linear) and m.bias is not None:
                # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                nn.init.constant_(m.bias, 0)
        # 检查条件 isinstance(m, nn.LayerNorm)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.LayerNorm):
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.bias, 0)
            # 调用 nn.init.constant_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            nn.init.constant_(m.weight, 1.0)
        # 检查条件 isinstance(m, nn.Conv2d)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif isinstance(m, nn.Conv2d):
            # 设置fan_out（fan_out）：计算或取得 m.kernel_size[0] * m.kernel_size[1] * m.out_channels，供当前 _init_weights 中的后续语句使用。
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            # 调用 m.weight.data.normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            # 检查条件 m.bias is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if m.bias is not None:
                # 调用 m.bias.data.zero_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
                m.bias.data.zero_()

    # 定义 init_weights 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def init_weights(self, pretrained=None):
        # 检查条件 isinstance(pretrained, str)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if isinstance(pretrained, str):
            # 设置logger（logger）：计算或取得 1，供当前 init_weights 中的后续语句使用。
            logger = 1
            #load_checkpoint(self, pretrained, map_location='cpu', strict=False, logger=logger)

    # 定义 reset_drop_path 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def reset_drop_path(self, drop_path_rate):
        # 设置dpr（dpr）：计算或取得 [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]，供当前 reset_drop_path 中的后续语句使用。
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]
        # 设置cur（cur）：计算或取得 0，供当前 reset_drop_path 中的后续语句使用。
        cur = 0
        # 遍历 range(self.depths[0])，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(self.depths[0]):
            # 设置self.block1[i].drop_path.drop_prob（self.block1[i].drop_path.drop_prob）：计算或取得 dpr[cur + i]，供当前 reset_drop_path 中的后续语句使用。
            self.block1[i].drop_path.drop_prob = dpr[cur + i]

        # 更新cur（cur）：计算或取得 self.depths[0]，供当前 reset_drop_path 中的后续语句使用。
        cur += self.depths[0]
        # 遍历 range(self.depths[1])，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(self.depths[1]):
            # 设置self.block2[i].drop_path.drop_prob（self.block2[i].drop_path.drop_prob）：计算或取得 dpr[cur + i]，供当前 reset_drop_path 中的后续语句使用。
            self.block2[i].drop_path.drop_prob = dpr[cur + i]

        # 更新cur（cur）：计算或取得 self.depths[1]，供当前 reset_drop_path 中的后续语句使用。
        cur += self.depths[1]
        # 遍历 range(self.depths[2])，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(self.depths[2]):
            # 设置self.block3[i].drop_path.drop_prob（self.block3[i].drop_path.drop_prob）：计算或取得 dpr[cur + i]，供当前 reset_drop_path 中的后续语句使用。
            self.block3[i].drop_path.drop_prob = dpr[cur + i]

        # 更新cur（cur）：计算或取得 self.depths[2]，供当前 reset_drop_path 中的后续语句使用。
        cur += self.depths[2]
        # 遍历 range(self.depths[3])，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(self.depths[3]):
            # 设置self.block4[i].drop_path.drop_prob（self.block4[i].drop_path.drop_prob）：计算或取得 dpr[cur + i]，供当前 reset_drop_path 中的后续语句使用。
            self.block4[i].drop_path.drop_prob = dpr[cur + i]

    # 定义 freeze_patch_emb 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def freeze_patch_emb(self):
        # 设置self.patch_embed1.requires_grad（self.patch_embed1.requires_grad）：计算或取得 False，供当前 freeze_patch_emb 中的后续语句使用。
        self.patch_embed1.requires_grad = False

    # 应用装饰器 torch.jit.ignore，改变或声明该函数的调用方式。
    @torch.jit.ignore
    # 定义 no_weight_decay 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def no_weight_decay(self):
        # 结束当前函数并将 {'pos_embed1', 'pos_embed2', 'pos_embed3', 'pos_embed4', 'cls_token'} # has pos_embed may be better 返回调用者，作为后续计算或判断的输入。
        return {'pos_embed1', 'pos_embed2', 'pos_embed3', 'pos_embed4', 'cls_token'}  # has pos_embed may be better

    # 定义 get_classifier 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def get_classifier(self):
        # 结束当前函数并将 self.head 返回调用者，作为后续计算或判断的输入。
        return self.head

    # 定义 reset_classifier 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def reset_classifier(self, num_classes, global_pool=''):
        # 设置self.num_classes（self.num_classes）：计算或取得 num_classes，供当前 reset_classifier 中的后续语句使用。
        self.num_classes = num_classes
        # 设置self.head（self.head）：创建线性映射，将最后一维投影到指定特征维度。
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    # def _get_pos_embed(self, pos_embed, patch_embed, H, W):
    #     if H * W == self.patch_embed1.num_patches:
    #         return pos_embed
    #     else:
    #         return F.interpolate(
    #             pos_embed.reshape(1, patch_embed.H, patch_embed.W, -1).permute(0, 3, 1, 2),
    #             size=(H, W), mode="bilinear").reshape(1, -1, H * W).permute(0, 2, 1)

    # 定义 forward_features 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward_features(self, x):
        # 设置批量维度（B）：计算或取得 x.shape[0]，供当前 forward_features 中的后续语句使用。
        B = x.shape[0]
        # 设置outs（outs）：计算或取得 []，供当前 forward_features 中的后续语句使用。
        outs = []
        
        # stage 1
        # 设置x, H, W（x, H, W）：计算或取得 self.patch_embed1(x)，供当前 forward_features 中的后续语句使用。
        x, H, W = self.patch_embed1(x)
        # 遍历 enumerate(self.block1)，每次将当前元素绑定给 i, blk，然后执行循环体。
        for i, blk in enumerate(self.block1):
            # 设置当前特征张量（x）：计算或取得 blk(x, H, W)，供当前 forward_features 中的后续语句使用。
            x = blk(x, H, W)
        # 设置当前特征张量（x）：计算或取得 self.norm1(x)，供当前 forward_features 中的后续语句使用。
        x = self.norm1(x)
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        # 将本次结果追加到 outs，保留现有列表记录供后续汇总。
        outs.append(x)

        # stage 2
        # 设置x, H, W（x, H, W）：计算或取得 self.patch_embed2(x)，供当前 forward_features 中的后续语句使用。
        x, H, W = self.patch_embed2(x)
        # 遍历 enumerate(self.block2)，每次将当前元素绑定给 i, blk，然后执行循环体。
        for i, blk in enumerate(self.block2):
            # 设置当前特征张量（x）：计算或取得 blk(x, H, W)，供当前 forward_features 中的后续语句使用。
            x = blk(x, H, W)
        # 设置当前特征张量（x）：计算或取得 self.norm2(x)，供当前 forward_features 中的后续语句使用。
        x = self.norm2(x)
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        # 将本次结果追加到 outs，保留现有列表记录供后续汇总。
        outs.append(x)

        # stage 3
        # 设置x, H, W（x, H, W）：计算或取得 self.patch_embed3(x)，供当前 forward_features 中的后续语句使用。
        x, H, W = self.patch_embed3(x)
        # 遍历 enumerate(self.block3)，每次将当前元素绑定给 i, blk，然后执行循环体。
        for i, blk in enumerate(self.block3):
            # 设置当前特征张量（x）：计算或取得 blk(x, H, W)，供当前 forward_features 中的后续语句使用。
            x = blk(x, H, W)
        # 设置当前特征张量（x）：计算或取得 self.norm3(x)，供当前 forward_features 中的后续语句使用。
        x = self.norm3(x)
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        # 将本次结果追加到 outs，保留现有列表记录供后续汇总。
        outs.append(x)

        # stage 4
        # 设置x, H, W（x, H, W）：计算或取得 self.patch_embed4(x)，供当前 forward_features 中的后续语句使用。
        x, H, W = self.patch_embed4(x)
        # 遍历 enumerate(self.block4)，每次将当前元素绑定给 i, blk，然后执行循环体。
        for i, blk in enumerate(self.block4):
            # 设置当前特征张量（x）：计算或取得 blk(x, H, W)，供当前 forward_features 中的后续语句使用。
            x = blk(x, H, W)
        # 设置当前特征张量（x）：计算或取得 self.norm4(x)，供当前 forward_features 中的后续语句使用。
        x = self.norm4(x)
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        # 将本次结果追加到 outs，保留现有列表记录供后续汇总。
        outs.append(x)

        # 结束当前函数并将 outs 返回调用者，作为后续计算或判断的输入。
        return outs

        # return x.mean(dim=1)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x):
        # 设置当前特征张量（x）：计算或取得 self.forward_features(x)，供当前 forward 中的后续语句使用。
        x = self.forward_features(x)
        # x = self.head(x)

        # 结束当前函数并将 x 返回调用者，作为后续计算或判断的输入。
        return x


# 定义 DWConv 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class DWConv(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, dim=768):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(DWConv, self).__init__()
        # 设置self.dwconv（self.dwconv）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x, H, W):
        # 设置B, N, C（B, N, C）：计算或取得 x.shape，供当前 forward 中的后续语句使用。
        B, N, C = x.shape
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.transpose(1, 2).view(B, C, H, W)
        # 设置当前特征张量（x）：计算或取得 self.dwconv(x)，供当前 forward 中的后续语句使用。
        x = self.dwconv(x)
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.flatten(2).transpose(1, 2)

        # 结束当前函数并将 x 返回调用者，作为后续计算或判断的输入。
        return x


# 定义 _conv_filter 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _conv_filter(state_dict, patch_size=16):
    """ convert patch embedding weight from manual patchify + linear proj to conv"""
    # 设置out_dict（out_dict）：初始化容器，随后按需要填充数据或记录。
    out_dict = {}
    # 遍历 state_dict.items()，每次将当前元素绑定给 k, v，然后执行循环体。
    for k, v in state_dict.items():
        # 检查条件 'patch_embed.proj.weight' in k；仅条件成立时进入下方分支，否则继续检查后续分支。
        if 'patch_embed.proj.weight' in k:
            # 设置v（v）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            v = v.reshape((v.shape[0], 3, patch_size, patch_size))
        # 设置out_dict[k]（out_dict[k]）：计算或取得 v，供当前 _conv_filter 中的后续语句使用。
        out_dict[k] = v

    # 结束当前函数并将 out_dict 返回调用者，作为后续计算或判断的输入。
    return out_dict


# 应用装饰器 register_model，改变或声明该函数的调用方式。
@register_model
# 定义 pvt_v2_b0 类，继承 PyramidVisionTransformerImpr；将相关状态与操作封装为可复用对象。
class pvt_v2_b0(PyramidVisionTransformerImpr):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, **kwargs):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(pvt_v2_b0, self).__init__(
            # 设置patch_size（patch_size）：计算或取得 4, embed_dims=[32, 64, 160, 256], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],，供当前 __init__ 中的后续语句使用。
            patch_size=4, embed_dims=[32, 64, 160, 256], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],
            # 设置qkv_bias（qkv_bias）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[2, 2, 2, 2], sr_ratios=[8, 4, 2, 1],
            # 设置drop_rate（drop_rate）：计算或取得 0.0, drop_path_rate=0.1)，供当前 __init__ 中的后续语句使用。
            drop_rate=0.0, drop_path_rate=0.1)



# 应用装饰器 register_model，改变或声明该函数的调用方式。
@register_model
# 定义 pvt_v2_b1 类，继承 PyramidVisionTransformerImpr；将相关状态与操作封装为可复用对象。
class pvt_v2_b1(PyramidVisionTransformerImpr):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, **kwargs):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(pvt_v2_b1, self).__init__(
            # 设置patch_size（patch_size）：计算或取得 4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],，供当前 __init__ 中的后续语句使用。
            patch_size=4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],
            # 设置qkv_bias（qkv_bias）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[2, 2, 2, 2], sr_ratios=[8, 4, 2, 1],
            # 设置drop_rate（drop_rate）：计算或取得 0.0, drop_path_rate=0.1)，供当前 __init__ 中的后续语句使用。
            drop_rate=0.0, drop_path_rate=0.1)

# 应用装饰器 register_model，改变或声明该函数的调用方式。
@register_model
# 定义 pvt_v2_b2 类，继承 PyramidVisionTransformerImpr；将相关状态与操作封装为可复用对象。
class pvt_v2_b2(PyramidVisionTransformerImpr):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, **kwargs):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(pvt_v2_b2, self).__init__(
            # 设置patch_size（patch_size）：计算或取得 4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],，供当前 __init__ 中的后续语句使用。
            patch_size=4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],
            # 设置qkv_bias（qkv_bias）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1],
            # 设置drop_rate（drop_rate）：计算或取得 0.0, drop_path_rate=0.1)，供当前 __init__ 中的后续语句使用。
            drop_rate=0.0, drop_path_rate=0.1)

# 应用装饰器 register_model，改变或声明该函数的调用方式。
@register_model
# 定义 pvt_v2_b3 类，继承 PyramidVisionTransformerImpr；将相关状态与操作封装为可复用对象。
class pvt_v2_b3(PyramidVisionTransformerImpr):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, **kwargs):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(pvt_v2_b3, self).__init__(
            # 设置patch_size（patch_size）：计算或取得 4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],，供当前 __init__ 中的后续语句使用。
            patch_size=4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],
            # 设置qkv_bias（qkv_bias）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[3, 4, 18, 3], sr_ratios=[8, 4, 2, 1],
            # 设置drop_rate（drop_rate）：计算或取得 0.0, drop_path_rate=0.1)，供当前 __init__ 中的后续语句使用。
            drop_rate=0.0, drop_path_rate=0.1)

# 应用装饰器 register_model，改变或声明该函数的调用方式。
@register_model
# 定义 pvt_v2_b4 类，继承 PyramidVisionTransformerImpr；将相关状态与操作封装为可复用对象。
class pvt_v2_b4(PyramidVisionTransformerImpr):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, **kwargs):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(pvt_v2_b4, self).__init__(
            # 设置patch_size（patch_size）：计算或取得 4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],，供当前 __init__ 中的后续语句使用。
            patch_size=4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],
            # 设置qkv_bias（qkv_bias）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[3, 8, 27, 3], sr_ratios=[8, 4, 2, 1],
            # 设置drop_rate（drop_rate）：计算或取得 0.0, drop_path_rate=0.1)，供当前 __init__ 中的后续语句使用。
            drop_rate=0.0, drop_path_rate=0.1)


# 应用装饰器 register_model，改变或声明该函数的调用方式。
@register_model
# 定义 pvt_v2_b5 类，继承 PyramidVisionTransformerImpr；将相关状态与操作封装为可复用对象。
class pvt_v2_b5(PyramidVisionTransformerImpr):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, **kwargs):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(pvt_v2_b5, self).__init__(
            # 设置patch_size（patch_size）：计算或取得 4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4],，供当前 __init__ 中的后续语句使用。
            patch_size=4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4],
            # 设置qkv_bias（qkv_bias）：创建归一化层，按该层定义的维度规范化激活并使用配置的可学习参数。
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[3, 6, 40, 3], sr_ratios=[8, 4, 2, 1],
            # 设置drop_rate（drop_rate）：计算或取得 0.0, drop_path_rate=0.1)，供当前 __init__ 中的后续语句使用。
            drop_rate=0.0, drop_path_rate=0.1)
