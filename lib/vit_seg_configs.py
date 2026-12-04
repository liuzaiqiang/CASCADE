# 从 lib.project_paths 引入 PRETRAINED_ROOT，供本文件的vit_seg_configs.py逻辑调用。
from lib.project_paths import PRETRAINED_ROOT
# 导入 ml_collections，使后续代码可以访问对应库的接口。
import ml_collections

# 定义 get_b16_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_b16_config():
    """Returns the ViT-B/16 configuration."""
    # 设置模型或运行配置（config）：计算或取得 ml_collections.ConfigDict()，供当前 get_b16_config 中的后续语句使用。
    config = ml_collections.ConfigDict()
    # 设置config.patches（config.patches）：计算或取得 ml_collections.ConfigDict({'size': (16, 16)})，供当前 get_b16_config 中的后续语句使用。
    config.patches = ml_collections.ConfigDict({'size': (16, 16)})
    # 设置config.hidden_size（config.hidden_size）：计算或取得 768，供当前 get_b16_config 中的后续语句使用。
    config.hidden_size = 768
    # 设置config.transformer（config.transformer）：计算或取得 ml_collections.ConfigDict()，供当前 get_b16_config 中的后续语句使用。
    config.transformer = ml_collections.ConfigDict()
    # 设置config.transformer.mlp_dim（config.transformer.mlp_dim）：计算或取得 3072，供当前 get_b16_config 中的后续语句使用。
    config.transformer.mlp_dim = 3072
    # 设置config.transformer.num_heads（config.transformer.num_heads）：计算或取得 12，供当前 get_b16_config 中的后续语句使用。
    config.transformer.num_heads = 12
    # 设置config.transformer.num_layers（config.transformer.num_layers）：计算或取得 12，供当前 get_b16_config 中的后续语句使用。
    config.transformer.num_layers = 12
    # 设置config.transformer.attention_dropout_rate（config.transformer.attention_dropout_rate）：计算或取得 0.0，供当前 get_b16_config 中的后续语句使用。
    config.transformer.attention_dropout_rate = 0.0
    # 设置config.transformer.dropout_rate（config.transformer.dropout_rate）：计算或取得 0.1，供当前 get_b16_config 中的后续语句使用。
    config.transformer.dropout_rate = 0.1

    # 设置config.classifier（config.classifier）：计算或取得 'seg'，供当前 get_b16_config 中的后续语句使用。
    config.classifier = 'seg'
    # 设置config.representation_size（config.representation_size）：计算或取得 None，供当前 get_b16_config 中的后续语句使用。
    config.representation_size = None
    # 设置config.resnet_pretrained_path（config.resnet_pretrained_path）：计算或取得 None，供当前 get_b16_config 中的后续语句使用。
    config.resnet_pretrained_path = None
    # 设置config.pretrained_path（config.pretrained_path）：计算或取得 str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'ViT-B_16.npz')，供当前 get_b16_config 中的后续语句使用。
    config.pretrained_path = str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'ViT-B_16.npz')
    # 设置config.patch_size（config.patch_size）：计算或取得 16，供当前 get_b16_config 中的后续语句使用。
    config.patch_size = 16

    # 设置config.decoder_channels（config.decoder_channels）：计算或取得 (256, 128, 64, 16)，供当前 get_b16_config 中的后续语句使用。
    config.decoder_channels = (256, 128, 64, 16)
    # 设置config.n_classes（config.n_classes）：计算或取得 2，供当前 get_b16_config 中的后续语句使用。
    config.n_classes = 2
    # 设置config.activation（config.activation）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
    config.activation = 'softmax'
    # 结束当前函数并将 config 返回调用者，作为后续计算或判断的输入。
    return config


# 定义 get_testing 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_testing():
    """Returns a minimal configuration for testing."""
    # 设置模型或运行配置（config）：计算或取得 ml_collections.ConfigDict()，供当前 get_testing 中的后续语句使用。
    config = ml_collections.ConfigDict()
    # 设置config.patches（config.patches）：计算或取得 ml_collections.ConfigDict({'size': (16, 16)})，供当前 get_testing 中的后续语句使用。
    config.patches = ml_collections.ConfigDict({'size': (16, 16)})
    # 设置config.hidden_size（config.hidden_size）：计算或取得 1，供当前 get_testing 中的后续语句使用。
    config.hidden_size = 1
    # 设置config.transformer（config.transformer）：计算或取得 ml_collections.ConfigDict()，供当前 get_testing 中的后续语句使用。
    config.transformer = ml_collections.ConfigDict()
    # 设置config.transformer.mlp_dim（config.transformer.mlp_dim）：计算或取得 1，供当前 get_testing 中的后续语句使用。
    config.transformer.mlp_dim = 1
    # 设置config.transformer.num_heads（config.transformer.num_heads）：计算或取得 1，供当前 get_testing 中的后续语句使用。
    config.transformer.num_heads = 1
    # 设置config.transformer.num_layers（config.transformer.num_layers）：计算或取得 1，供当前 get_testing 中的后续语句使用。
    config.transformer.num_layers = 1
    # 设置config.transformer.attention_dropout_rate（config.transformer.attention_dropout_rate）：计算或取得 0.0，供当前 get_testing 中的后续语句使用。
    config.transformer.attention_dropout_rate = 0.0
    # 设置config.transformer.dropout_rate（config.transformer.dropout_rate）：计算或取得 0.1，供当前 get_testing 中的后续语句使用。
    config.transformer.dropout_rate = 0.1
    # 设置config.classifier（config.classifier）：计算或取得 'token'，供当前 get_testing 中的后续语句使用。
    config.classifier = 'token'
    # 设置config.representation_size（config.representation_size）：计算或取得 None，供当前 get_testing 中的后续语句使用。
    config.representation_size = None
    # 结束当前函数并将 config 返回调用者，作为后续计算或判断的输入。
    return config

# 定义 get_r50_b16_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_r50_b16_config():
    """Returns the Resnet50 + ViT-B/16 configuration."""
    # 设置模型或运行配置（config）：计算或取得 get_b16_config()，供当前 get_r50_b16_config 中的后续语句使用。
    config = get_b16_config()
    # 设置config.patches.grid（config.patches.grid）：计算或取得 (16, 16)，供当前 get_r50_b16_config 中的后续语句使用。
    config.patches.grid = (16, 16)
    # 设置config.resnet（config.resnet）：计算或取得 ml_collections.ConfigDict()，供当前 get_r50_b16_config 中的后续语句使用。
    config.resnet = ml_collections.ConfigDict()
    # 设置config.resnet.num_layers（config.resnet.num_layers）：计算或取得 (3, 4, 9)，供当前 get_r50_b16_config 中的后续语句使用。
    config.resnet.num_layers = (3, 4, 9)
    # 设置config.resnet.width_factor（config.resnet.width_factor）：计算或取得 1，供当前 get_r50_b16_config 中的后续语句使用。
    config.resnet.width_factor = 1

    # 设置config.classifier（config.classifier）：计算或取得 'seg'，供当前 get_r50_b16_config 中的后续语句使用。
    config.classifier = 'seg'
    # 设置config.pretrained_path（config.pretrained_path）：计算或取得 str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'R50+ViT-B_16.npz')，供当前 get_r50_b16_config 中的后续语句使用。
    config.pretrained_path = str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'R50+ViT-B_16.npz')
    # 设置config.decoder_channels（config.decoder_channels）：计算或取得 (256, 128, 64, 16)，供当前 get_r50_b16_config 中的后续语句使用。
    config.decoder_channels = (256, 128, 64, 16)
    # 设置config.skip_channels（config.skip_channels）：计算或取得 [512, 256, 64, 16]，供当前 get_r50_b16_config 中的后续语句使用。
    config.skip_channels = [512, 256, 64, 16]
    # 设置config.n_classes（config.n_classes）：计算或取得 2，供当前 get_r50_b16_config 中的后续语句使用。
    config.n_classes = 2
    # 设置config.n_skip（config.n_skip）：计算或取得 3，供当前 get_r50_b16_config 中的后续语句使用。
    config.n_skip = 3
    # 设置config.activation（config.activation）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
    config.activation = 'softmax'

    # 结束当前函数并将 config 返回调用者，作为后续计算或判断的输入。
    return config


# 定义 get_b32_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_b32_config():
    """Returns the ViT-B/32 configuration."""
    # 设置模型或运行配置（config）：计算或取得 get_b16_config()，供当前 get_b32_config 中的后续语句使用。
    config = get_b16_config()
    # 设置config.patches.size（config.patches.size）：计算或取得 (32, 32)，供当前 get_b32_config 中的后续语句使用。
    config.patches.size = (32, 32)
    # 设置config.pretrained_path（config.pretrained_path）：计算或取得 str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'ViT-B_32.npz')，供当前 get_b32_config 中的后续语句使用。
    config.pretrained_path = str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'ViT-B_32.npz')
    # 结束当前函数并将 config 返回调用者，作为后续计算或判断的输入。
    return config


# 定义 get_l16_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_l16_config():
    """Returns the ViT-L/16 configuration."""
    # 设置模型或运行配置（config）：计算或取得 ml_collections.ConfigDict()，供当前 get_l16_config 中的后续语句使用。
    config = ml_collections.ConfigDict()
    # 设置config.patches（config.patches）：计算或取得 ml_collections.ConfigDict({'size': (16, 16)})，供当前 get_l16_config 中的后续语句使用。
    config.patches = ml_collections.ConfigDict({'size': (16, 16)})
    # 设置config.hidden_size（config.hidden_size）：计算或取得 1024，供当前 get_l16_config 中的后续语句使用。
    config.hidden_size = 1024
    # 设置config.transformer（config.transformer）：计算或取得 ml_collections.ConfigDict()，供当前 get_l16_config 中的后续语句使用。
    config.transformer = ml_collections.ConfigDict()
    # 设置config.transformer.mlp_dim（config.transformer.mlp_dim）：计算或取得 4096，供当前 get_l16_config 中的后续语句使用。
    config.transformer.mlp_dim = 4096
    # 设置config.transformer.num_heads（config.transformer.num_heads）：计算或取得 16，供当前 get_l16_config 中的后续语句使用。
    config.transformer.num_heads = 16
    # 设置config.transformer.num_layers（config.transformer.num_layers）：计算或取得 24，供当前 get_l16_config 中的后续语句使用。
    config.transformer.num_layers = 24
    # 设置config.transformer.attention_dropout_rate（config.transformer.attention_dropout_rate）：计算或取得 0.0，供当前 get_l16_config 中的后续语句使用。
    config.transformer.attention_dropout_rate = 0.0
    # 设置config.transformer.dropout_rate（config.transformer.dropout_rate）：计算或取得 0.1，供当前 get_l16_config 中的后续语句使用。
    config.transformer.dropout_rate = 0.1
    # 设置config.representation_size（config.representation_size）：计算或取得 None，供当前 get_l16_config 中的后续语句使用。
    config.representation_size = None

    # custom
    # 设置config.classifier（config.classifier）：计算或取得 'seg'，供当前 get_l16_config 中的后续语句使用。
    config.classifier = 'seg'
    # 设置config.resnet_pretrained_path（config.resnet_pretrained_path）：计算或取得 None，供当前 get_l16_config 中的后续语句使用。
    config.resnet_pretrained_path = None
    # 设置config.pretrained_path（config.pretrained_path）：计算或取得 str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'ViT-L_16.npz')，供当前 get_l16_config 中的后续语句使用。
    config.pretrained_path = str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'ViT-L_16.npz')
    # 设置config.decoder_channels（config.decoder_channels）：计算或取得 (256, 128, 64, 16)，供当前 get_l16_config 中的后续语句使用。
    config.decoder_channels = (256, 128, 64, 16)
    # 设置config.n_classes（config.n_classes）：计算或取得 2，供当前 get_l16_config 中的后续语句使用。
    config.n_classes = 2
    # 设置config.activation（config.activation）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
    config.activation = 'softmax'
    # 结束当前函数并将 config 返回调用者，作为后续计算或判断的输入。
    return config


# 定义 get_r50_l16_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_r50_l16_config():
    """Returns the Resnet50 + ViT-L/16 configuration. customized """
    # 设置模型或运行配置（config）：计算或取得 get_l16_config()，供当前 get_r50_l16_config 中的后续语句使用。
    config = get_l16_config()
    # 设置config.patches.grid（config.patches.grid）：计算或取得 (16, 16)，供当前 get_r50_l16_config 中的后续语句使用。
    config.patches.grid = (16, 16)
    # 设置config.resnet（config.resnet）：计算或取得 ml_collections.ConfigDict()，供当前 get_r50_l16_config 中的后续语句使用。
    config.resnet = ml_collections.ConfigDict()
    # 设置config.resnet.num_layers（config.resnet.num_layers）：计算或取得 (3, 4, 9)，供当前 get_r50_l16_config 中的后续语句使用。
    config.resnet.num_layers = (3, 4, 9)
    # 设置config.resnet.width_factor（config.resnet.width_factor）：计算或取得 1，供当前 get_r50_l16_config 中的后续语句使用。
    config.resnet.width_factor = 1

    # 设置config.classifier（config.classifier）：计算或取得 'seg'，供当前 get_r50_l16_config 中的后续语句使用。
    config.classifier = 'seg'
    # 设置config.resnet_pretrained_path（config.resnet_pretrained_path）：计算或取得 str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'R50+ViT-B_16.npz')，供当前 get_r50_l16_config 中的后续语句使用。
    config.resnet_pretrained_path = str(PRETRAINED_ROOT / 'vit' / 'imagenet21k' / 'R50+ViT-B_16.npz')
    # 设置config.decoder_channels（config.decoder_channels）：计算或取得 (256, 128, 64, 16)，供当前 get_r50_l16_config 中的后续语句使用。
    config.decoder_channels = (256, 128, 64, 16)
    # 设置config.skip_channels（config.skip_channels）：计算或取得 [512, 256, 64, 16]，供当前 get_r50_l16_config 中的后续语句使用。
    config.skip_channels = [512, 256, 64, 16]
    # 设置config.n_classes（config.n_classes）：计算或取得 2，供当前 get_r50_l16_config 中的后续语句使用。
    config.n_classes = 2
    # 设置config.activation（config.activation）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
    config.activation = 'softmax'
    # 结束当前函数并将 config 返回调用者，作为后续计算或判断的输入。
    return config


# 定义 get_l32_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_l32_config():
    """Returns the ViT-L/32 configuration."""
    # 设置模型或运行配置（config）：计算或取得 get_l16_config()，供当前 get_l32_config 中的后续语句使用。
    config = get_l16_config()
    # 设置config.patches.size（config.patches.size）：计算或取得 (32, 32)，供当前 get_l32_config 中的后续语句使用。
    config.patches.size = (32, 32)
    # 结束当前函数并将 config 返回调用者，作为后续计算或判断的输入。
    return config


# 定义 get_h14_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_h14_config():
    """Returns the ViT-L/16 configuration."""
    # 设置模型或运行配置（config）：计算或取得 ml_collections.ConfigDict()，供当前 get_h14_config 中的后续语句使用。
    config = ml_collections.ConfigDict()
    # 设置config.patches（config.patches）：计算或取得 ml_collections.ConfigDict({'size': (14, 14)})，供当前 get_h14_config 中的后续语句使用。
    config.patches = ml_collections.ConfigDict({'size': (14, 14)})
    # 设置config.hidden_size（config.hidden_size）：计算或取得 1280，供当前 get_h14_config 中的后续语句使用。
    config.hidden_size = 1280
    # 设置config.transformer（config.transformer）：计算或取得 ml_collections.ConfigDict()，供当前 get_h14_config 中的后续语句使用。
    config.transformer = ml_collections.ConfigDict()
    # 设置config.transformer.mlp_dim（config.transformer.mlp_dim）：计算或取得 5120，供当前 get_h14_config 中的后续语句使用。
    config.transformer.mlp_dim = 5120
    # 设置config.transformer.num_heads（config.transformer.num_heads）：计算或取得 16，供当前 get_h14_config 中的后续语句使用。
    config.transformer.num_heads = 16
    # 设置config.transformer.num_layers（config.transformer.num_layers）：计算或取得 32，供当前 get_h14_config 中的后续语句使用。
    config.transformer.num_layers = 32
    # 设置config.transformer.attention_dropout_rate（config.transformer.attention_dropout_rate）：计算或取得 0.0，供当前 get_h14_config 中的后续语句使用。
    config.transformer.attention_dropout_rate = 0.0
    # 设置config.transformer.dropout_rate（config.transformer.dropout_rate）：计算或取得 0.1，供当前 get_h14_config 中的后续语句使用。
    config.transformer.dropout_rate = 0.1
    # 设置config.classifier（config.classifier）：计算或取得 'token'，供当前 get_h14_config 中的后续语句使用。
    config.classifier = 'token'
    # 设置config.representation_size（config.representation_size）：计算或取得 None，供当前 get_h14_config 中的后续语句使用。
    config.representation_size = None

    # 结束当前函数并将 config 返回调用者，作为后续计算或判断的输入。
    return config
