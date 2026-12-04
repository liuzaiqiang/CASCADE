# coding=utf-8
# 从 __future__ 引入 absolute_import，供本文件的cnn_vit_backbone.py逻辑调用。
from __future__ import absolute_import
# 从 __future__ 引入 division，供本文件的cnn_vit_backbone.py逻辑调用。
from __future__ import division
# 从 __future__ 引入 print_function，供本文件的cnn_vit_backbone.py逻辑调用。
from __future__ import print_function

# 导入 copy，使后续代码可以访问对应库的接口。
import copy
# 导入 logging，使后续代码可以访问对应库的接口。
import logging
# 导入 math，使后续代码可以访问对应库的接口。
import math

# 从 os.path 引入 join as pjoin，供本文件的cnn_vit_backbone.py逻辑调用。
from os.path import join as pjoin

# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn as nn，使后续代码可以访问对应库的接口。
import torch.nn as nn
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np

# 从 torch.nn 引入 CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm，供本文件的cnn_vit_backbone.py逻辑调用。
from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
# 从 torch.nn.modules.utils 引入 _pair，供本文件的cnn_vit_backbone.py逻辑调用。
from torch.nn.modules.utils import _pair
# 从 scipy 引入 ndimage，供本文件的cnn_vit_backbone.py逻辑调用。
from scipy import ndimage
# 从 . 引入 vit_seg_configs as configs，供本文件的cnn_vit_backbone.py逻辑调用。
from . import vit_seg_configs as configs
# 从 .vit_seg_modeling_resnet_skip 引入 ResNetV2，供本文件的cnn_vit_backbone.py逻辑调用。
from .vit_seg_modeling_resnet_skip import ResNetV2

# 设置logger（logger）：计算或取得 logging.getLogger(__name__)，供当前 cnn_vit_backbone.py 中的后续语句使用。
logger = logging.getLogger(__name__)


# 设置ATTENTION_Q（ATTENTION_Q）：计算或取得 "MultiHeadDotProductAttention_1/query"，供当前 cnn_vit_backbone.py 中的后续语句使用。
ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
# 设置ATTENTION_K（ATTENTION_K）：计算或取得 "MultiHeadDotProductAttention_1/key"，供当前 cnn_vit_backbone.py 中的后续语句使用。
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
# 设置ATTENTION_V（ATTENTION_V）：计算或取得 "MultiHeadDotProductAttention_1/value"，供当前 cnn_vit_backbone.py 中的后续语句使用。
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
# 设置ATTENTION_OUT（ATTENTION_OUT）：计算或取得 "MultiHeadDotProductAttention_1/out"，供当前 cnn_vit_backbone.py 中的后续语句使用。
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
# 设置FC_0（FC_0）：计算或取得 "MlpBlock_3/Dense_0"，供当前 cnn_vit_backbone.py 中的后续语句使用。
FC_0 = "MlpBlock_3/Dense_0"
# 设置FC_1（FC_1）：计算或取得 "MlpBlock_3/Dense_1"，供当前 cnn_vit_backbone.py 中的后续语句使用。
FC_1 = "MlpBlock_3/Dense_1"
# 设置ATTENTION_NORM（ATTENTION_NORM）：计算或取得 "LayerNorm_0"，供当前 cnn_vit_backbone.py 中的后续语句使用。
ATTENTION_NORM = "LayerNorm_0"
# 设置MLP_NORM（MLP_NORM）：计算或取得 "LayerNorm_2"，供当前 cnn_vit_backbone.py 中的后续语句使用。
MLP_NORM = "LayerNorm_2"


# 定义 np2th 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW."""
    # 检查条件 conv；仅条件成立时进入下方分支，否则继续检查后续分支。
    if conv:
        # 设置weights（weights）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        weights = weights.transpose([3, 2, 0, 1])
    # 结束当前函数并将 torch.from_numpy(weights) 返回调用者，作为后续计算或判断的输入。
    return torch.from_numpy(weights)


# 定义 swish 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def swish(x):
    # 结束当前函数并将 x * torch.sigmoid(x) 返回调用者，作为后续计算或判断的输入。
    return x * torch.sigmoid(x)


# 设置ACT2FN（ACT2FN）：初始化容器，随后按需要填充数据或记录。
ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}


# 定义 Attention 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Attention(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, config, vis):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(Attention, self).__init__()
        # 设置self.vis（self.vis）：计算或取得 vis，供当前 __init__ 中的后续语句使用。
        self.vis = vis
        # 设置self.num_attention_heads（self.num_attention_heads）：计算或取得 config.transformer["num_heads"]，供当前 __init__ 中的后续语句使用。
        self.num_attention_heads = config.transformer["num_heads"]
        # 设置self.attention_head_size（self.attention_head_size）：计算或取得 int(config.hidden_size / self.num_attention_heads)，供当前 __init__ 中的后续语句使用。
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        # 设置self.all_head_size（self.all_head_size）：计算或取得 self.num_attention_heads * self.attention_head_size，供当前 __init__ 中的后续语句使用。
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        # 设置self.query（self.query）：计算或取得 Linear(config.hidden_size, self.all_head_size)，供当前 __init__ 中的后续语句使用。
        self.query = Linear(config.hidden_size, self.all_head_size)
        # 设置self.key（self.key）：计算或取得 Linear(config.hidden_size, self.all_head_size)，供当前 __init__ 中的后续语句使用。
        self.key = Linear(config.hidden_size, self.all_head_size)
        # 设置self.value（self.value）：计算或取得 Linear(config.hidden_size, self.all_head_size)，供当前 __init__ 中的后续语句使用。
        self.value = Linear(config.hidden_size, self.all_head_size)

        # 设置self.out（self.out）：计算或取得 Linear(config.hidden_size, config.hidden_size)，供当前 __init__ 中的后续语句使用。
        self.out = Linear(config.hidden_size, config.hidden_size)
        # 设置self.attn_dropout（self.attn_dropout）：计算或取得 Dropout(config.transformer["attention_dropout_rate"])，供当前 __init__ 中的后续语句使用。
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        # 设置self.proj_dropout（self.proj_dropout）：计算或取得 Dropout(config.transformer["attention_dropout_rate"])，供当前 __init__ 中的后续语句使用。
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        # 设置self.softmax（self.softmax）：计算或取得 Softmax(dim=-1)，供当前 __init__ 中的后续语句使用。
        self.softmax = Softmax(dim=-1)

    # 定义 transpose_for_scores 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def transpose_for_scores(self, x):
        # 设置new_x_shape（new_x_shape）：计算或取得 x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)，供当前 transpose_for_scores 中的后续语句使用。
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        # 设置当前特征张量（x）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
        x = x.view(*new_x_shape)
        # 结束当前函数并将 x.permute(0, 2, 1, 3) 返回调用者，作为后续计算或判断的输入。
        return x.permute(0, 2, 1, 3)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, hidden_states):
        # 设置mixed_query_layer（mixed_query_layer）：计算或取得 self.query(hidden_states)，供当前 forward 中的后续语句使用。
        mixed_query_layer = self.query(hidden_states)
        # 设置mixed_key_layer（mixed_key_layer）：计算或取得 self.key(hidden_states)，供当前 forward 中的后续语句使用。
        mixed_key_layer = self.key(hidden_states)
        # 设置mixed_value_layer（mixed_value_layer）：计算或取得 self.value(hidden_states)，供当前 forward 中的后续语句使用。
        mixed_value_layer = self.value(hidden_states)

        # 设置Query张量（query_layer）：计算或取得 self.transpose_for_scores(mixed_query_layer)，供当前 forward 中的后续语句使用。
        query_layer = self.transpose_for_scores(mixed_query_layer)
        # 设置Key张量（key_layer）：计算或取得 self.transpose_for_scores(mixed_key_layer)，供当前 forward 中的后续语句使用。
        key_layer = self.transpose_for_scores(mixed_key_layer)
        # 设置Value张量（value_layer）：计算或取得 self.transpose_for_scores(mixed_value_layer)，供当前 forward 中的后续语句使用。
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # 设置未归一化注意力分数（attention_scores）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        # 设置未归一化注意力分数（attention_scores）：计算或取得 attention_scores / math.sqrt(self.attention_head_size)，供当前 forward 中的后续语句使用。
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # 设置归一化注意力概率（attention_probs）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
        attention_probs = self.softmax(attention_scores)
        # 设置weights（weights）：计算或取得 attention_probs if self.vis else None，供当前 forward 中的后续语句使用。
        weights = attention_probs if self.vis else None
        # 设置归一化注意力概率（attention_probs）：计算或取得 self.attn_dropout(attention_probs)，供当前 forward 中的后续语句使用。
        attention_probs = self.attn_dropout(attention_probs)

        # 设置注意力加权后的上下文（context_layer）：执行矩阵乘法，按对应的维度收缩并得到新的相关性或加权特征。
        context_layer = torch.matmul(attention_probs, value_layer)
        # 设置注意力加权后的上下文（context_layer）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        # 设置new_context_layer_shape（new_context_layer_shape）：计算或取得 context_layer.size()[:-2] + (self.all_head_size,)，供当前 forward 中的后续语句使用。
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        # 设置注意力加权后的上下文（context_layer）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
        context_layer = context_layer.view(*new_context_layer_shape)
        # 设置attention_output（attention_output）：计算或取得 self.out(context_layer)，供当前 forward 中的后续语句使用。
        attention_output = self.out(context_layer)
        # 设置attention_output（attention_output）：计算或取得 self.proj_dropout(attention_output)，供当前 forward 中的后续语句使用。
        attention_output = self.proj_dropout(attention_output)
        # 结束当前函数并将 attention_output, weights 返回调用者，作为后续计算或判断的输入。
        return attention_output, weights


# 定义 Mlp 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Mlp(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, config):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(Mlp, self).__init__()
        # 设置self.fc1（self.fc1）：计算或取得 Linear(config.hidden_size, config.transformer["mlp_dim"])，供当前 __init__ 中的后续语句使用。
        self.fc1 = Linear(config.hidden_size, config.transformer["mlp_dim"])
        # 设置self.fc2（self.fc2）：计算或取得 Linear(config.transformer["mlp_dim"], config.hidden_size)，供当前 __init__ 中的后续语句使用。
        self.fc2 = Linear(config.transformer["mlp_dim"], config.hidden_size)
        # 设置self.act_fn（self.act_fn）：计算或取得 ACT2FN["gelu"]，供当前 __init__ 中的后续语句使用。
        self.act_fn = ACT2FN["gelu"]
        # 设置self.dropout（self.dropout）：计算或取得 Dropout(config.transformer["dropout_rate"])，供当前 __init__ 中的后续语句使用。
        self.dropout = Dropout(config.transformer["dropout_rate"])

        # 调用 self._init_weights，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self._init_weights()

    # 定义 _init_weights 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def _init_weights(self):
        # 调用 nn.init.xavier_uniform_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
        nn.init.xavier_uniform_(self.fc1.weight)
        # 调用 nn.init.xavier_uniform_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
        nn.init.xavier_uniform_(self.fc2.weight)
        # 调用 nn.init.normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
        nn.init.normal_(self.fc1.bias, std=1e-6)
        # 调用 nn.init.normal_，执行当前 _init_weights 所需的操作；参数决定处理对象和行为。
        nn.init.normal_(self.fc2.bias, std=1e-6)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x):
        # 设置当前特征张量（x）：计算或取得 self.fc1(x)，供当前 forward 中的后续语句使用。
        x = self.fc1(x)
        # 设置当前特征张量（x）：计算或取得 self.act_fn(x)，供当前 forward 中的后续语句使用。
        x = self.act_fn(x)
        # 设置当前特征张量（x）：计算或取得 self.dropout(x)，供当前 forward 中的后续语句使用。
        x = self.dropout(x)
        # 设置当前特征张量（x）：计算或取得 self.fc2(x)，供当前 forward 中的后续语句使用。
        x = self.fc2(x)
        # 设置当前特征张量（x）：计算或取得 self.dropout(x)，供当前 forward 中的后续语句使用。
        x = self.dropout(x)
        # 结束当前函数并将 x 返回调用者，作为后续计算或判断的输入。
        return x


# 定义 Embeddings 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Embeddings(nn.Module):
    """Construct the embeddings from patch, position embeddings.
    """
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, config, img_size, in_channels=3):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(Embeddings, self).__init__()
        # 设置self.hybrid（self.hybrid）：计算或取得 None，供当前 __init__ 中的后续语句使用。
        self.hybrid = None
        # 设置self.config（self.config）：计算或取得 config，供当前 __init__ 中的后续语句使用。
        self.config = config
        # 设置self.in_channels（self.in_channels）：计算或取得 in_channels，供当前 __init__ 中的后续语句使用。
        self.in_channels = in_channels
        # 设置网络输入边长（img_size）：计算或取得 _pair(img_size)，供当前 __init__ 中的后续语句使用。
        img_size = _pair(img_size)

        if self.config.patches.get("grid") is not None:   # ResNet
            # 设置grid_size（grid_size）：计算或取得 self.config.patches["grid"]，供当前 __init__ 中的后续语句使用。
            grid_size = self.config.patches["grid"]
            # 设置patch_size（patch_size）：计算或取得 (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])，供当前 __init__ 中的后续语句使用。
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            # 设置patch_size_real（patch_size_real）：计算或取得 (patch_size[0] * 16, patch_size[1] * 16)，供当前 __init__ 中的后续语句使用。
            patch_size_real = (patch_size[0] * 16, patch_size[1] * 16)
            # 设置n_patches（n_patches）：计算或取得 (img_size[0] // patch_size_real[0]) * (img_size[1] // patch_size_real[1])，供当前 __init__ 中的后续语句使用。
            n_patches = (img_size[0] // patch_size_real[0]) * (img_size[1] // patch_size_real[1])  
            # 设置self.hybrid（self.hybrid）：计算或取得 True，供当前 __init__ 中的后续语句使用。
            self.hybrid = True
        # 上述条件不成立时执行此备用分支。
        else:
            # 设置patch_size（patch_size）：计算或取得 _pair(self.config.patches["size"])，供当前 __init__ 中的后续语句使用。
            patch_size = _pair(self.config.patches["size"])
            # 设置n_patches（n_patches）：计算或取得 (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])，供当前 __init__ 中的后续语句使用。
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            # 设置self.hybrid（self.hybrid）：计算或取得 False，供当前 __init__ 中的后续语句使用。
            self.hybrid = False

        # 检查条件 self.hybrid；仅条件成立时进入下方分支，否则继续检查后续分支。
        if self.hybrid:
            # 设置self.hybrid_model（self.hybrid_model）：计算或取得 ResNetV2(block_units=config.resnet.num_layers, width_factor=config.resnet.width_factor)，供当前 __init__ 中的后续语句使用。
            self.hybrid_model = ResNetV2(block_units=config.resnet.num_layers, width_factor=config.resnet.width_factor)
            # 设置self.in_channels（self.in_channels）：计算或取得 self.hybrid_model.width * 16，供当前 __init__ 中的后续语句使用。
            self.in_channels = self.hybrid_model.width * 16
        # 设置self.patch_embeddings（self.patch_embeddings）：计算或取得 Conv2d(in_channels=self.in_channels,，供当前 __init__ 中的后续语句使用。
        self.patch_embeddings = Conv2d(in_channels=self.in_channels,
                                       # 设置out_channels（out_channels）：计算或取得 self.config.hidden_size,，供当前 __init__ 中的后续语句使用。
                                       out_channels=self.config.hidden_size,
                                       # 设置kernel_size（kernel_size）：计算或取得 patch_size,，供当前 __init__ 中的后续语句使用。
                                       kernel_size=patch_size,
                                       # 设置stride（stride）：计算或取得 patch_size)，供当前 __init__ 中的后续语句使用。
                                       stride=patch_size)
        # 设置self.position_embeddings（self.position_embeddings）：计算或取得 nn.Parameter(torch.zeros(1, n_patches, self.config.hidden_size))，供当前 __init__ 中的后续语句使用。
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, self.config.hidden_size))

        # 设置self.dropout（self.dropout）：计算或取得 Dropout(config.transformer["dropout_rate"])，供当前 __init__ 中的后续语句使用。
        self.dropout = Dropout(config.transformer["dropout_rate"])


    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x, im_size=224):
        # 检查条件 self.hybrid；仅条件成立时进入下方分支，否则继续检查后续分支。
        if self.hybrid:
            # 设置x, features（x, features）：计算或取得 self.hybrid_model(x)，供当前 forward 中的后续语句使用。
            x, features = self.hybrid_model(x)
        # 上述条件不成立时执行此备用分支。
        else:
            # 设置编码器多尺度特征（features）：计算或取得 None，供当前 forward 中的后续语句使用。
            features = None
        # 设置网络输入边长（img_size）：计算或取得 _pair(im_size)，供当前 forward 中的后续语句使用。
        img_size = _pair(im_size)

        if self.config.patches.get("grid") is not None:   # ResNet
            # 设置grid_size（grid_size）：计算或取得 self.config.patches["grid"]，供当前 forward 中的后续语句使用。
            grid_size = self.config.patches["grid"]
            # 设置patch_size（patch_size）：计算或取得 (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])，供当前 forward 中的后续语句使用。
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            # 设置patch_size_real（patch_size_real）：计算或取得 (patch_size[0] * 16, patch_size[1] * 16)，供当前 forward 中的后续语句使用。
            patch_size_real = (patch_size[0] * 16, patch_size[1] * 16)
            # 设置n_patches（n_patches）：计算或取得 (img_size[0] // patch_size_real[0]) * (img_size[1] // patch_size_real[1])，供当前 forward 中的后续语句使用。
            n_patches = (img_size[0] // patch_size_real[0]) * (img_size[1] // patch_size_real[1])  
        # 上述条件不成立时执行此备用分支。
        else:
            # 设置patch_size（patch_size）：计算或取得 _pair(self.config.patches["size"])，供当前 forward 中的后续语句使用。
            patch_size = _pair(self.config.patches["size"])
            # 设置n_patches（n_patches）：计算或取得 (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])，供当前 forward 中的后续语句使用。
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        # 设置self.patch_embeddings（self.patch_embeddings）：计算或取得 Conv2d(in_channels=self.in_channels,，供当前 forward 中的后续语句使用。
        self.patch_embeddings = Conv2d(in_channels=self.in_channels,
                                       # 设置out_channels（out_channels）：计算或取得 self.config.hidden_size,，供当前 forward 中的后续语句使用。
                                       out_channels=self.config.hidden_size,
                                       # 设置kernel_size（kernel_size）：计算或取得 patch_size,，供当前 forward 中的后续语句使用。
                                       kernel_size=patch_size,
                                       # 设置stride（stride）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
                                       stride=patch_size).cuda()
        # 设置self.position_embeddings（self.position_embeddings）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, self.config.hidden_size).cuda())
        
        # 设置当前特征张量（x）：计算或取得 self.patch_embeddings(x) # (B, hidden. n_patches^(1/2), n_patches^(1/2))，供当前 forward 中的后续语句使用。
        x = self.patch_embeddings(x)  # (B, hidden. n_patches^(1/2), n_patches^(1/2))
        # 设置当前特征张量（x）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
        x = x.flatten(2)
        # 设置当前特征张量（x）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        x = x.transpose(-1, -2)  # (B, n_patches, hidden)

        # 设置embeddings（embeddings）：计算或取得 x + self.position_embeddings，供当前 forward 中的后续语句使用。
        embeddings = x + self.position_embeddings
        # 设置embeddings（embeddings）：计算或取得 self.dropout(embeddings)，供当前 forward 中的后续语句使用。
        embeddings = self.dropout(embeddings)
        # 结束当前函数并将 embeddings, features 返回调用者，作为后续计算或判断的输入。
        return embeddings, features


# 定义 Block 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Block(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, config, vis):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(Block, self).__init__()
        # 设置self.hidden_size（self.hidden_size）：计算或取得 config.hidden_size，供当前 __init__ 中的后续语句使用。
        self.hidden_size = config.hidden_size
        # 设置self.attention_norm（self.attention_norm）：计算或取得 LayerNorm(config.hidden_size, eps=1e-6)，供当前 __init__ 中的后续语句使用。
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        # 设置self.ffn_norm（self.ffn_norm）：计算或取得 LayerNorm(config.hidden_size, eps=1e-6)，供当前 __init__ 中的后续语句使用。
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        # 设置self.ffn（self.ffn）：计算或取得 Mlp(config)，供当前 __init__ 中的后续语句使用。
        self.ffn = Mlp(config)
        # 设置self.attn（self.attn）：计算或取得 Attention(config, vis)，供当前 __init__ 中的后续语句使用。
        self.attn = Attention(config, vis)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, x):
        # 设置空间高度（h）：计算或取得 x，供当前 forward 中的后续语句使用。
        h = x
        # 设置当前特征张量（x）：计算或取得 self.attention_norm(x)，供当前 forward 中的后续语句使用。
        x = self.attention_norm(x)
        # 设置x, weights（x, weights）：计算或取得 self.attn(x)，供当前 forward 中的后续语句使用。
        x, weights = self.attn(x)
        # 设置当前特征张量（x）：计算或取得 x + h，供当前 forward 中的后续语句使用。
        x = x + h

        # 设置空间高度（h）：计算或取得 x，供当前 forward 中的后续语句使用。
        h = x
        # 设置当前特征张量（x）：计算或取得 self.ffn_norm(x)，供当前 forward 中的后续语句使用。
        x = self.ffn_norm(x)
        # 设置当前特征张量（x）：计算或取得 self.ffn(x)，供当前 forward 中的后续语句使用。
        x = self.ffn(x)
        # 设置当前特征张量（x）：计算或取得 x + h，供当前 forward 中的后续语句使用。
        x = x + h
        # 结束当前函数并将 x, weights 返回调用者，作为后续计算或判断的输入。
        return x, weights

    # 定义 load_from 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def load_from(self, weights, n_block):
        # 设置ROOT（ROOT）：计算或取得 f"Transformer/encoderblock_{n_block}"，供当前 load_from 中的后续语句使用。
        ROOT = f"Transformer/encoderblock_{n_block}"
        # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
        with torch.no_grad():
            # 设置query_weight（query_weight）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            query_weight = np2th(weights[pjoin(ROOT, ATTENTION_Q, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            # 设置key_weight（key_weight）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            key_weight = np2th(weights[pjoin(ROOT, ATTENTION_K, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            # 设置value_weight（value_weight）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            value_weight = np2th(weights[pjoin(ROOT, ATTENTION_V, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            # 设置out_weight（out_weight）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            out_weight = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "kernel")]).view(self.hidden_size, self.hidden_size).t()

            # 设置query_bias（query_bias）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            query_bias = np2th(weights[pjoin(ROOT, ATTENTION_Q, "bias")]).view(-1)
            # 设置key_bias（key_bias）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            key_bias = np2th(weights[pjoin(ROOT, ATTENTION_K, "bias")]).view(-1)
            # 设置value_bias（value_bias）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            value_bias = np2th(weights[pjoin(ROOT, ATTENTION_V, "bias")]).view(-1)
            # 设置out_bias（out_bias）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            out_bias = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "bias")]).view(-1)

            # 调用 self.attn.query.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attn.query.weight.copy_(query_weight)
            # 调用 self.attn.key.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attn.key.weight.copy_(key_weight)
            # 调用 self.attn.value.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attn.value.weight.copy_(value_weight)
            # 调用 self.attn.out.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attn.out.weight.copy_(out_weight)
            # 调用 self.attn.query.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attn.query.bias.copy_(query_bias)
            # 调用 self.attn.key.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attn.key.bias.copy_(key_bias)
            # 调用 self.attn.value.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attn.value.bias.copy_(value_bias)
            # 调用 self.attn.out.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attn.out.bias.copy_(out_bias)

            # 设置mlp_weight_0（mlp_weight_0）：计算或取得 np2th(weights[pjoin(ROOT, FC_0, "kernel")]).t()，供当前 load_from 中的后续语句使用。
            mlp_weight_0 = np2th(weights[pjoin(ROOT, FC_0, "kernel")]).t()
            # 设置mlp_weight_1（mlp_weight_1）：计算或取得 np2th(weights[pjoin(ROOT, FC_1, "kernel")]).t()，供当前 load_from 中的后续语句使用。
            mlp_weight_1 = np2th(weights[pjoin(ROOT, FC_1, "kernel")]).t()
            # 设置mlp_bias_0（mlp_bias_0）：计算或取得 np2th(weights[pjoin(ROOT, FC_0, "bias")]).t()，供当前 load_from 中的后续语句使用。
            mlp_bias_0 = np2th(weights[pjoin(ROOT, FC_0, "bias")]).t()
            # 设置mlp_bias_1（mlp_bias_1）：计算或取得 np2th(weights[pjoin(ROOT, FC_1, "bias")]).t()，供当前 load_from 中的后续语句使用。
            mlp_bias_1 = np2th(weights[pjoin(ROOT, FC_1, "bias")]).t()

            # 调用 self.ffn.fc1.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.ffn.fc1.weight.copy_(mlp_weight_0)
            # 调用 self.ffn.fc2.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.ffn.fc2.weight.copy_(mlp_weight_1)
            # 调用 self.ffn.fc1.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.ffn.fc1.bias.copy_(mlp_bias_0)
            # 调用 self.ffn.fc2.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.ffn.fc2.bias.copy_(mlp_bias_1)

            # 调用 self.attention_norm.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attention_norm.weight.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "scale")]))
            # 调用 self.attention_norm.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.attention_norm.bias.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "bias")]))
            # 调用 self.ffn_norm.weight.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.ffn_norm.weight.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "scale")]))
            # 调用 self.ffn_norm.bias.copy_，执行当前 load_from 所需的操作；参数决定处理对象和行为。
            self.ffn_norm.bias.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "bias")]))


# 定义 Encoder 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Encoder(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, config, vis):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(Encoder, self).__init__()
        # 设置self.vis（self.vis）：计算或取得 vis，供当前 __init__ 中的后续语句使用。
        self.vis = vis
        # 设置self.layer（self.layer）：注册子模块容器，确保内部层纳入模型参数、设备迁移和state_dict管理。
        self.layer = nn.ModuleList()
        # 设置self.encoder_norm（self.encoder_norm）：计算或取得 LayerNorm(config.hidden_size, eps=1e-6)，供当前 __init__ 中的后续语句使用。
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        # 遍历 range(config.transformer["num_layers"])，每次将当前元素绑定给 _，然后执行循环体。
        for _ in range(config.transformer["num_layers"]):
            # 设置layer（layer）：计算或取得 Block(config, vis)，供当前 __init__ 中的后续语句使用。
            layer = Block(config, vis)
            # 将本次结果追加到 self.layer，保留现有列表记录供后续汇总。
            self.layer.append(copy.deepcopy(layer))

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, hidden_states):
        # 设置attn_weights（attn_weights）：计算或取得 []，供当前 forward 中的后续语句使用。
        attn_weights = []
        # 遍历 self.layer，每次将当前元素绑定给 layer_block，然后执行循环体。
        for layer_block in self.layer:
            # 设置hidden_states, weights（hidden_states, weights）：计算或取得 layer_block(hidden_states)，供当前 forward 中的后续语句使用。
            hidden_states, weights = layer_block(hidden_states)
            # 检查条件 self.vis；仅条件成立时进入下方分支，否则继续检查后续分支。
            if self.vis:
                # 将本次结果追加到 attn_weights，保留现有列表记录供后续汇总。
                attn_weights.append(weights)
        # 设置encoded（encoded）：计算或取得 self.encoder_norm(hidden_states)，供当前 forward 中的后续语句使用。
        encoded = self.encoder_norm(hidden_states)
        # 结束当前函数并将 encoded, attn_weights 返回调用者，作为后续计算或判断的输入。
        return encoded, attn_weights


# 定义 Transformer 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class Transformer(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, config, img_size, vis):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(Transformer, self).__init__()
        # 设置self.embeddings（self.embeddings）：计算或取得 Embeddings(config, img_size=img_size)，供当前 __init__ 中的后续语句使用。
        self.embeddings = Embeddings(config, img_size=img_size)
        # 设置self.encoder（self.encoder）：计算或取得 Encoder(config, vis)，供当前 __init__ 中的后续语句使用。
        self.encoder = Encoder(config, vis)

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, input_ids, im_size=224):
        # 设置embedding_output, features（embedding_output, features）：计算或取得 self.embeddings(input_ids, im_size)，供当前 forward 中的后续语句使用。
        embedding_output, features = self.embeddings(input_ids, im_size)
        # 设置encoded, attn_weights（encoded, attn_weights）：计算或取得 self.encoder(embedding_output) # (B, n_patch, hidden)，供当前 forward 中的后续语句使用。
        encoded, attn_weights = self.encoder(embedding_output)  # (B, n_patch, hidden)
        # 结束当前函数并将 encoded, attn_weights, features 返回调用者，作为后续计算或判断的输入。
        return encoded, attn_weights, features

# 定义 SegmentationHead 类，继承 nn.Sequential；将相关状态与操作封装为可复用对象。
class SegmentationHead(nn.Sequential):

    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
        # 设置conv2d（conv2d）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
        conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        # 设置upsampling（upsampling）：构造指定的激活、正则化或恒等操作，具体行为由对应PyTorch模块决定。
        upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super().__init__(conv2d, upsampling)
                                           
# 设置CONFIGS（CONFIGS）：初始化容器，随后按需要填充数据或记录。
CONFIGS = {
    'ViT-B_16': configs.get_b16_config(),
    'ViT-B_32': configs.get_b32_config(),
    'ViT-L_16': configs.get_l16_config(),
    'ViT-L_32': configs.get_l32_config(),
    'ViT-H_14': configs.get_h14_config(),
    'R50-ViT-B_16': configs.get_r50_b16_config(),
    'R50-ViT-L_16': configs.get_r50_l16_config(),
    'testing': configs.get_testing(),
}


