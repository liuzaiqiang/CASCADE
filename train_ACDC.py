# 从 lib.project_paths 引入 ACDC_ROOT, MODEL_OUTPUT_ROOT，供本文件的train_ACDC.py逻辑调用。
from lib.project_paths import ACDC_ROOT, MODEL_OUTPUT_ROOT
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 logging，使后续代码可以访问对应库的接口。
import logging
# 导入 argparse，使后续代码可以访问对应库的接口。
import argparse
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn as nn，使后续代码可以访问对应库的接口。
import torch.nn as nn
# 导入 torch.optim as optim，使后续代码可以访问对应库的接口。
import torch.optim as optim
# 从 torch.nn.modules.loss 引入 CrossEntropyLoss，供本文件的train_ACDC.py逻辑调用。
from torch.nn.modules.loss import CrossEntropyLoss
# 导入 torchvision，使后续代码可以访问对应库的接口。
import torchvision
# 从 torchvision 引入 transforms，供本文件的train_ACDC.py逻辑调用。
from torchvision import transforms
# 从 torch.utils.data 引入 DataLoader，供本文件的train_ACDC.py逻辑调用。
from torch.utils.data import DataLoader
# 导入 torch.backends.cudnn as cudnn，使后续代码可以访问对应库的接口。
import torch.backends.cudnn as cudnn
# 导入 random，使后续代码可以访问对应库的接口。
import random

# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
import time
import sys
# 从 medpy.metric 引入 dc,hd95，供本文件的train_ACDC.py逻辑调用。
from medpy.metric import dc,hd95


# 从 utils.utils 引入 DiceLoss, calculate_dice_percase, val_single_volume，供本文件的train_ACDC.py逻辑调用。
from utils.utils import DiceLoss, calculate_dice_percase, val_single_volume
# 从 utils.dataset_ACDC 引入 ACDCdataset, RandomGenerator，供本文件的train_ACDC.py逻辑调用。
from utils.dataset_ACDC import ACDCdataset, RandomGenerator
# 从 test_ACDC 引入 inference，供本文件的train_ACDC.py逻辑调用。
from test_ACDC import inference
# 从 lib.networks 引入 TransCASCADE, PVT_CASCADE，供本文件的train_ACDC.py逻辑调用。
from lib.networks import TransCASCADE, PVT_CASCADE
# 从 lib.cnn_vit_backbone 引入 CONFIGS as CONFIGS_ViT_seg，供本文件的train_ACDC.py逻辑调用。
from lib.cnn_vit_backbone import CONFIGS as CONFIGS_ViT_seg
# 从 utils.polyp_candidate_selection 引入 ArchivedTopN, validate_polyp_topk, save_best_if_improved，供本文件的train_ACDC.py逻辑调用。
from utils.polyp_candidate_selection import ArchivedTopN, validate_polyp_topk, save_best_if_improved
# 从 utils.synapse_candidate_selection 引入 should_enter_topk，供本文件的train_ACDC.py逻辑调用。
from utils.synapse_candidate_selection import should_enter_topk

# 设置命令行参数解析器（parser）：计算或取得 argparse.ArgumentParser()，供当前 train_ACDC.py 中的后续语句使用。
parser = argparse.ArgumentParser()
# 注册命令行选项 --batch_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--batch_size", type=int, default=12, help="batch size")
# 注册命令行选项 --lr；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
# 注册命令行选项 --max_epochs；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--max_epochs", type=int, default=150)
# 注册命令行选项 --save_last；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--save_last", type=int, choices=[0, 1], default=1)
# 注册命令行选项 --img_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--img_size", type=int, default=224)
# 注册命令行选项 --save_path；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--save_path", default=str(MODEL_OUTPUT_ROOT))
# 注册命令行选项 --n_gpu；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--n_gpu", type=int, default=1)
# 注册命令行选项 --checkpoint；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--checkpoint", default=None)
# 注册命令行选项 --list_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--list_dir", default=str(ACDC_ROOT / "lists_ACDC"))
# 注册命令行选项 --root_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--root_dir", default=str(ACDC_ROOT))
# 注册命令行选项 --volume_path；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--volume_path", default=str(ACDC_ROOT / "test"))
# 注册命令行选项 --z_spacing；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--z_spacing", type=int, default=10)
# 注册命令行选项 --num_classes；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument("--num_classes", type=int, default=4)
# 注册命令行选项 --test_save_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--test_save_dir', default='./predictions', help='saving prediction as nii!')
# 注册命令行选项 --deterministic；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--deterministic', type=int,  default=1,
                    # 设置help（help）：计算或取得 'whether use deterministic training')，供当前 train_ACDC.py 中的后续语句使用。
                    help='whether use deterministic training')
# 注册命令行选项 --seed；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--seed', type=int,
                    # 设置default（default）：计算或取得 2222, help='random seed')，供当前 train_ACDC.py 中的后续语句使用。
                    default=2222, help='random seed')
# 注册命令行选项 --n_skip；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--n_skip', type=int,
                    # 设置default（default）：计算或取得 3, help='using number of skip-connect, default is num')，供当前 train_ACDC.py 中的后续语句使用。
                    default=3, help='using number of skip-connect, default is num')
# 注册命令行选项 --vit_name；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--vit_name', type=str,
                    # 设置default（default）：计算或取得 'R50-ViT-B_16', help='select one vit model')，供当前 train_ACDC.py 中的后续语句使用。
                    default='R50-ViT-B_16', help='select one vit model')
# 注册命令行选项 --vit_patches_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--vit_patches_size', type=int,
                    # 设置default（default）：计算或取得 16, help='vit_patches_size, default is 16')，供当前 train_ACDC.py 中的后续语句使用。
                    default=16, help='vit_patches_size, default is 16')                    
# 注册命令行选项 --model_variant；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--model_variant', choices=['PVT-CASCADE','TransCASCADE'], default='TransCASCADE')
# 注册命令行选项 --pretrained_weight；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--pretrained_weight', default=None)
# 注册命令行选项 --acdc_topk_enabled；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--acdc_topk_enabled', type=int, choices=[0, 1], default=1)
# 注册命令行选项 --acdc_topk_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--acdc_topk_size', type=int, default=6)
# 注册命令行选项 --acdc_topk_dice_threshold；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--acdc_topk_dice_threshold', type=float, default=80.0, help='minimum validation Dice in percent [0,100]')
# 设置解析后的运行参数（args）：解析实际命令行参数；运行时显式参数覆盖默认配置。
args = parser.parse_args()
# 调用 validate_polyp_topk，执行当前 train_ACDC.py 所需的操作；参数决定处理对象和行为。
validate_polyp_topk(args.acdc_topk_enabled, args.acdc_topk_size, args.acdc_topk_dice_threshold)

# 检查条件 not args.deterministic；仅条件成立时进入下方分支，否则继续检查后续分支。
if not args.deterministic:
    # 设置cudnn.benchmark（cudnn.benchmark）：计算或取得 True，供当前 train_ACDC.py 中的后续语句使用。
    cudnn.benchmark = True
    # 设置cudnn.deterministic（cudnn.deterministic）：计算或取得 False，供当前 train_ACDC.py 中的后续语句使用。
    cudnn.deterministic = False
# 上述条件不成立时执行此备用分支。
else:
    # 设置cudnn.benchmark（cudnn.benchmark）：计算或取得 False，供当前 train_ACDC.py 中的后续语句使用。
    cudnn.benchmark = False
    # 设置cudnn.deterministic（cudnn.deterministic）：计算或取得 True，供当前 train_ACDC.py 中的后续语句使用。
    cudnn.deterministic = True
    
# 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
random.seed(args.seed)
# 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
np.random.seed(args.seed)
# 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
torch.manual_seed(args.seed)
# 调用 torch.cuda.manual_seed，执行当前 train_ACDC.py 所需的操作；参数决定处理对象和行为。
torch.cuda.manual_seed(args.seed)

# 设置ViT配置（config_vit）：计算或取得 CONFIGS_ViT_seg[args.vit_name]，供当前 train_ACDC.py 中的后续语句使用。
config_vit = CONFIGS_ViT_seg[args.vit_name]
# 设置config_vit.n_classes（config_vit.n_classes）：计算或取得 args.num_classes，供当前 train_ACDC.py 中的后续语句使用。
config_vit.n_classes = args.num_classes
# 设置config_vit.n_skip（config_vit.n_skip）：计算或取得 args.n_skip，供当前 train_ACDC.py 中的后续语句使用。
config_vit.n_skip = args.n_skip

# 设置args.is_pretrain（args.is_pretrain）：计算或取得 True，供当前 train_ACDC.py 中的后续语句使用。
args.is_pretrain = True
# 从 lib.experiment_paths 引入 reserve, record，供本文件的train_ACDC.py逻辑调用。
from lib.experiment_paths import reserve, record
# 检查条件 args.n_gpu != 1 or args.num_classes != 4 or args.img_size % 32；仅条件成立时进入下方分支，否则继续检查后续分支。
if args.n_gpu != 1 or args.num_classes != 4 or args.img_size % 32:
    # 显式抛出异常 ValueError("ACDC requires single GPU, four classes, image size divisible by 32")，停止当前无效流程，保留报错信息供排查。
    raise ValueError("ACDC requires single GPU, four classes, image size divisible by 32")
# 设置args.exp（args.exp）：计算或取得 args.model_variant + '_' + str(args.img_size)，供当前 train_ACDC.py 中的后续语句使用。
args.exp = args.model_variant + '_' + str(args.img_size)
# 设置本次实验权重目录（snapshot_path）：计算或取得 reserve("ACDC", "ACDC", args.model_variant, args.img_size, args.batch_size, args.max_epochs, args.lr, args.seed, args.sa，供当前 train_ACDC.py 中的后续语句使用。
snapshot_path = reserve("ACDC", "ACDC", args.model_variant, args.img_size, args.batch_size, args.max_epochs, args.lr, args.seed, args.save_path,
                        # 设置encoder（encoder）：计算或取得 'pvt_v2_b2' if args.model_variant == 'PVT-CASCADE' else args.vit_name,，供当前 train_ACDC.py 中的后续语句使用。
                        encoder='pvt_v2_b2' if args.model_variant == 'PVT-CASCADE' else args.vit_name,
                        # 设置n_skip（n_skip）：计算或取得 args.n_skip if args.model_variant == 'TransCASCADE' else None,，供当前 train_ACDC.py 中的后续语句使用。
                        n_skip=args.n_skip if args.model_variant == 'TransCASCADE' else None,
                        # 设置patch_size（patch_size）：计算或取得 args.vit_patches_size if args.model_variant == 'TransCASCADE' else None)，供当前 train_ACDC.py 中的后续语句使用。
                        patch_size=args.vit_patches_size if args.model_variant == 'TransCASCADE' else None)
# 从 lib.project_paths 引入 PVT_WEIGHT，供本文件的train_ACDC.py逻辑调用。
from lib.project_paths import PVT_WEIGHT
# 设置actual_pretrained（actual_pretrained）：计算或取得 args.pretrained_weight or (PVT_WEIGHT if args.model_variant == 'PVT-CASCADE' else config_vit.pretrained_path)，供当前 train_ACDC.py 中的后续语句使用。
actual_pretrained = args.pretrained_weight or (PVT_WEIGHT if args.model_variant == 'PVT-CASCADE' else config_vit.pretrained_path)
# 调用 record，执行当前 train_ACDC.py 所需的操作；参数决定处理对象和行为。
record(snapshot_path, args, family='acdc', pretrained=actual_pretrained, checkpoint=args.checkpoint)
# 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
print("RUN_OUTPUT:", snapshot_path, flush=True)

# 检查条件 args.vit_name.find('R50') != -1；仅条件成立时进入下方分支，否则继续检查后续分支。
if args.vit_name.find('R50') != -1:
    # 设置config_vit.patches.grid（config_vit.patches.grid）：计算或取得 (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))，供当前 train_ACDC.py 中的后续语句使用。
    config_vit.patches.grid = (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))

# 检查条件 args.model_variant == 'PVT-CASCADE'；仅条件成立时进入下方分支，否则继续检查后续分支。
if args.model_variant == 'PVT-CASCADE':
    # 设置分割网络（net）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
    net = PVT_CASCADE(n_class=args.num_classes, pretrained_path=args.pretrained_weight).cuda()
# 上述条件不成立时执行此备用分支。
else:
    # 设置分割网络（net）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
    net = TransCASCADE(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()
    # 从 lib.file_load_audit 引入 audit_load，供本文件的train_ACDC.py逻辑调用。
    from lib.file_load_audit import audit_load
    # 进入上下文 audit_load('encoder_pretrained', actual_pretrained, encoder=args.vit_name, loader='ViT load_from')；退出时由上下文管理器负责释放资源或恢复状态。
    with audit_load('encoder_pretrained', actual_pretrained, encoder=args.vit_name, loader='ViT load_from'):
        # 进入上下文 np.load(args.pretrained_weight or config_vit.pretrained_path, allow_pickle=False) as weights；退出时由上下文管理器负责释放资源或恢复状态。
        with np.load(args.pretrained_weight or config_vit.pretrained_path, allow_pickle=False) as weights:
            # 调用 net.load_from，执行当前 train_ACDC.py 所需的操作；参数决定处理对象和行为。
            net.load_from(weights=weights)
#net = PVT_CASCADE(n_class=config_vit.n_classes).cuda() # model initialization for PVT-CASCADE. comment above two lines if use PVT-CASCADE


# 检查条件 args.checkpoint；仅条件成立时进入下方分支，否则继续检查后续分支。
if args.checkpoint:
    # 从 lib.file_load_audit 引入 audit_load，供本文件的train_ACDC.py逻辑调用。
    from lib.file_load_audit import audit_load
    # 进入上下文 audit_load('segmentation_checkpoint', args.checkpoint, purpose='training_initialization', strict=True)；退出时由上下文管理器负责释放资源或恢复状态。
    with audit_load('segmentation_checkpoint', args.checkpoint, purpose='training_initialization', strict=True):
        # 将checkpoint中的参数映射到模型对应层；strict参数决定是否拒绝缺失或多余参数键。
        net.load_state_dict(torch.load(args.checkpoint))

# 设置train_dataset（train_dataset）：计算或取得 ACDCdataset(args.root_dir, args.list_dir, split="train", transform=，供当前 train_ACDC.py 中的后续语句使用。
train_dataset = ACDCdataset(args.root_dir, args.list_dir, split="train", transform=
                                   # 调用 transforms.Compose，执行当前 train_ACDC.py 所需的操作；参数决定处理对象和行为。
                                   transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
# 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
print("The length of train set is: {}".format(len(train_dataset)))
# 设置Train_loader（Train_loader）：构造数据加载器，按配置批量读取样本；shuffle、worker及batch_size决定读取方式。
Train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
# 设置db_val（db_val）：计算或取得 ACDCdataset(base_dir=args.root_dir, list_dir=args.list_dir, split="valid")，供当前 train_ACDC.py 中的后续语句使用。
db_val=ACDCdataset(base_dir=args.root_dir, list_dir=args.list_dir, split="valid")
# 设置验证数据加载器（valloader）：构造数据加载器，按配置批量读取样本；shuffle、worker及batch_size决定读取方式。
valloader=DataLoader(db_val, batch_size=1, shuffle=False)
# 正式训练不读取测试集。独立 test_ACDC.py 负责最终评估。

# 检查条件 args.n_gpu > 1；仅条件成立时进入下方分支，否则继续检查后续分支。
if args.n_gpu > 1:
    # 设置分割网络（net）：计算或取得 nn.DataParallel(net)，供当前 train_ACDC.py 中的后续语句使用。
    net = nn.DataParallel(net)

# 设置分割网络（net）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
net = net.cuda()
# 切换到训练模式，使BatchNorm与Dropout按训练行为工作；不等同于启用梯度计算。
net.train()
# 设置ce_loss（ce_loss）：计算或取得 CrossEntropyLoss()，供当前 train_ACDC.py 中的后续语句使用。
ce_loss = CrossEntropyLoss()
# 设置dice_loss（dice_loss）：计算或取得 DiceLoss(args.num_classes)，供当前 train_ACDC.py 中的后续语句使用。
dice_loss = DiceLoss(args.num_classes)
# 设置save_interval（save_interval）：计算或取得 args.n_skip，供当前 train_ACDC.py 中的后续语句使用。
save_interval = args.n_skip

# 设置iterator（iterator）：计算或取得 tqdm(range(0, args.max_epochs), ncols=70)，供当前 train_ACDC.py 中的后续语句使用。
iterator = range(args.max_epochs)
# 设置全局优化迭代计数（iter_num）：计算或取得 0，供当前 train_ACDC.py 中的后续语句使用。
iter_num = 0

# 设置Loss（Loss）：计算或取得 []，供当前 train_ACDC.py 中的后续语句使用。
Loss = []
# 设置Test_Accuracy（Test_Accuracy）：计算或取得 []，供当前 train_ACDC.py 中的后续语句使用。
Test_Accuracy = []

# 设置历史最高验证Dice（Best_dcs）：计算或取得 -1.0 # 全局best不受Top-N门槛限制，供当前 train_ACDC.py 中的后续语句使用。
Best_dcs = -1.0  # 全局best不受Top-N门槛限制
# 设置best_epoch（best_epoch）：计算或取得 None，供当前 train_ACDC.py 中的后续语句使用。
best_epoch = None
# 设置acdc_topn（acdc_topn）：计算或取得 (ArchivedTopN(snapshot_path, args.acdc_topk_size, args.acdc_topk_dice_threshold,，供当前 train_ACDC.py 中的后续语句使用。
acdc_topn = (ArchivedTopN(snapshot_path, args.acdc_topk_size, args.acdc_topk_dice_threshold,
                          # 设置'valid', family（'valid', family）：计算或取得 'acdc', ranking_metric='validation_mean_dice')，供当前 train_ACDC.py 中的后续语句使用。
                          'valid', family='acdc', ranking_metric='validation_mean_dice')
             if args.acdc_topk_enabled else None)
# 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
print('ACDC_TOPN enabled={} N={} threshold_percent={} retain_evicted=False'.format(
      args.acdc_topk_enabled, args.acdc_topk_size, args.acdc_topk_dice_threshold), flush=True)

# 调用 logging.basicConfig，执行当前 train_ACDC.py 所需的操作；参数决定处理对象和行为。
logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        # 设置format（format）：计算或取得 '[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')，供当前 train_ACDC.py 中的后续语句使用。
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
# 同一条epoch记录同时进入独立实验日志及nohup日志，不重复print。
logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))

# 设置max_iterations（max_iterations）：计算或取得 args.max_epochs * len(Train_loader)，供当前 train_ACDC.py 中的后续语句使用。
max_iterations = args.max_epochs * len(Train_loader)
# 设置base_lr（base_lr）：计算或取得 args.lr，供当前 train_ACDC.py 中的后续语句使用。
base_lr = args.lr
# 设置优化器（optimizer）：计算或取得 optim.AdamW(net.parameters(), lr=base_lr, weight_decay=0.0001)，供当前 train_ACDC.py 中的后续语句使用。
optimizer = optim.AdamW(net.parameters(), lr=base_lr, weight_decay=0.0001)
# 从 lib.experiment_paths 引入 record_model_runtime，供本文件的train_ACDC.py逻辑调用。
from lib.experiment_paths import record_model_runtime
# 调用 record_model_runtime，执行当前 train_ACDC.py 所需的操作；参数决定处理对象和行为。
record_model_runtime(snapshot_path, net, optimizer=optimizer,
                     # 设置loaders（loaders）：初始化容器，随后按需要填充数据或记录。
                     loaders={'train': Train_loader, 'valid': valloader},
                     # 设置details（details）：初始化容器，随后按需要填充数据或记录。
                     details={'selection_split': 'valid', 'loss': 'four-head CE/Dice'})
#optimizer = optim.SGD(net.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

# 评估或权重更新辅助操作不构建梯度图，减少显存占用并避免无意反向传播。
@torch.no_grad()
# 定义 val 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def val(organ_out=None):
    organ_sum=np.zeros(args.num_classes-1,dtype=np.float64)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    # 设置dc_sum（dc_sum）：计算或取得 0，供当前 val 中的后续语句使用。
    dc_sum=0
    # 设置评估指标累计值（metric_list）：计算或取得 0.0，供当前 val 中的后续语句使用。
    metric_list = 0.0
    # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
    net.eval()
    # 遍历 enumerate(valloader)，每次将当前元素绑定给 i, val_sampled_batch，然后执行循环体。
    for i, val_sampled_batch in enumerate(valloader):
        # 设置val_image_batch, val_label_batch（val_image_batch, val_label_batch）：计算或取得 val_sampled_batch["image"], val_sampled_batch["label"]，供当前 val 中的后续语句使用。
        val_image_batch, val_label_batch = val_sampled_batch["image"], val_sampled_batch["label"]
        # 设置val_image_batch, val_label_batch（val_image_batch, val_label_batch）：计算或取得 val_image_batch.type(torch.FloatTensor), val_label_batch.type(torch.FloatTensor)，供当前 val 中的后续语句使用。
        val_image_batch, val_label_batch = val_image_batch.type(torch.FloatTensor), val_label_batch.type(torch.FloatTensor)
        # 设置val_image_batch, val_label_batch（val_image_batch, val_label_batch）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
        val_image_batch, val_label_batch = val_image_batch.cuda().unsqueeze(1), val_label_batch.cuda().unsqueeze(1)
        # 设置p1, p2, p3, p4（p1, p2, p3, p4）：计算或取得 net(val_image_batch)，供当前 val 中的后续语句使用。
        p1, p2, p3, p4 = net(val_image_batch)
        # 设置val_outputs（val_outputs）：计算或取得 p1 + p2 + p3 + p4，供当前 val 中的后续语句使用。
        val_outputs = p1 + p2 + p3 + p4
        # 设置val_outputs（val_outputs）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
        val_outputs = torch.argmax(torch.softmax(val_outputs, dim=1), dim=1).squeeze(0)
        
        # 更新dc_sum（dc_sum）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
        p,g=val_outputs.cpu().numpy(),val_label_batch.squeeze().cpu().numpy()
        values=[dc(p==k,g==k) for k in range(1,args.num_classes)]
        dc_sum += np.mean(values)
        organ_sum += values
    # 设置当前评估Dice（performance）：计算或取得 dc_sum / len(valloader)，供当前 val 中的后续语句使用。
    performance = dc_sum / len(valloader)
    if organ_out is not None:organ_out.extend((organ_sum/len(valloader)).tolist())
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。

    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    # 结束当前函数并将 performance 返回调用者，作为后续计算或判断的输入。
    return performance 


# 遍历 iterator，每次将当前元素绑定给 epoch，然后执行循环体。
for epoch in iterator:
    epoch_begin = time.monotonic()
    # 切换到训练模式，使BatchNorm与Dropout按训练行为工作；不等同于启用梯度计算。
    net.train()
    # 设置train_loss（train_loss）：计算或取得 0，供当前 val 中的后续语句使用。
    train_loss = 0
    # 设置epoch_samples（epoch_samples）：计算或取得 0，供当前 val 中的后续语句使用。
    epoch_samples = 0
    # 遍历 enumerate(Train_loader)，每次将当前元素绑定给 i_batch, sampled_batch，然后执行循环体。
    for i_batch, sampled_batch in enumerate(Train_loader):
        # 设置image_batch, label_batch（image_batch, label_batch）：计算或取得 sampled_batch["image"], sampled_batch["label"]，供当前 val 中的后续语句使用。
        image_batch, label_batch = sampled_batch["image"], sampled_batch["label"]
        # 设置image_batch, label_batch（image_batch, label_batch）：计算或取得 image_batch.type(torch.FloatTensor), label_batch.type(torch.FloatTensor)，供当前 val 中的后续语句使用。
        image_batch, label_batch = image_batch.type(torch.FloatTensor), label_batch.type(torch.FloatTensor)
        # 设置image_batch, label_batch（image_batch, label_batch）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
        image_batch, label_batch = image_batch.cuda(), label_batch.cuda()

        # 设置p1, p2, p3, p4（p1, p2, p3, p4）：计算或取得 net(image_batch) # forward，供当前 val 中的后续语句使用。
        p1, p2, p3, p4 = net(image_batch) # forward
            
        # 设置四头融合前后模型输出（outputs）：计算或取得 p1 + p2 + p3 + p4 # additive output aggregation，供当前 val 中的后续语句使用。
        outputs = p1 + p2 + p3 + p4 # additive output aggregation
            
        # 设置loss_ce1（loss_ce1）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
        loss_ce1 = ce_loss(p1, label_batch[:].long())
        # 设置loss_ce2（loss_ce2）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
        loss_ce2 = ce_loss(p2, label_batch[:].long())
        # 设置loss_ce3（loss_ce3）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
        loss_ce3 = ce_loss(p3, label_batch[:].long())
        # 设置loss_ce4（loss_ce4）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
        loss_ce4 = ce_loss(p4, label_batch[:].long())
        # 设置loss_dice1（loss_dice1）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
        loss_dice1 = dice_loss(p1, label_batch, softmax=True)
        # 设置loss_dice2（loss_dice2）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
        loss_dice2 = dice_loss(p2, label_batch, softmax=True)
        # 设置loss_dice3（loss_dice3）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
        loss_dice3 = dice_loss(p3, label_batch, softmax=True)
        # 设置loss_dice4（loss_dice4）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
        loss_dice4 = dice_loss(p4, label_batch, softmax=True)
            

        # 设置loss_p1（loss_p1）：计算或取得 0.3 * loss_ce1 + 0.7 * loss_dice1，供当前 val 中的后续语句使用。
        loss_p1 = 0.3 * loss_ce1 + 0.7 * loss_dice1
        # 设置loss_p2（loss_p2）：计算或取得 0.3 * loss_ce2 + 0.7 * loss_dice2，供当前 val 中的后续语句使用。
        loss_p2 = 0.3 * loss_ce2 + 0.7 * loss_dice2
        # 设置loss_p3（loss_p3）：计算或取得 0.3 * loss_ce3 + 0.7 * loss_dice3，供当前 val 中的后续语句使用。
        loss_p3 = 0.3 * loss_ce3 + 0.7 * loss_dice3
        # 设置loss_p4（loss_p4）：计算或取得 0.3 * loss_ce4 + 0.7 * loss_dice4，供当前 val 中的后续语句使用。
        loss_p4 = 0.3 * loss_ce4 + 0.7 * loss_dice4
            
        # 设置alpha, beta, gamma, zeta（alpha, beta, gamma, zeta）：计算或取得 1., 1., 1., 1.，供当前 val 中的后续语句使用。
        alpha, beta, gamma, zeta = 1., 1., 1., 1.
        # 设置参与反向传播的损失（loss）：计算或取得 alpha * loss_p1 + beta * loss_p2 + gamma * loss_p3 + zeta * loss_p4 # current setting is for additive aggregation.，供当前 val 中的后续语句使用。
        loss = alpha * loss_p1 + beta * loss_p2 + gamma * loss_p3 + zeta * loss_p4 # current setting is for additive aggregation.
           
        # 清除上一优化步骤残留的参数梯度，防止非预期的梯度累积。
        optimizer.zero_grad()
        # 根据当前损失反向传播，计算可训练参数的梯度；此行本身不更新参数。
        loss.backward()
        # 利用当前反向传播所得梯度执行一次优化器更新，修改模型参数。
        optimizer.step()

        #lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9 # We did not use this
        # 设置lr_（lr_）：计算或取得 base_lr，供当前 val 中的后续语句使用。
        lr_ = base_lr
        # 遍历 optimizer.param_groups，每次将当前元素绑定给 param_group，然后执行循环体。
        for param_group in optimizer.param_groups:
            # 设置param_group['lr']（param_group['lr']）：计算或取得 lr_，供当前 val 中的后续语句使用。
            param_group['lr'] = lr_

        # 设置全局优化迭代计数（iter_num）：计算或取得 iter_num + 1，供当前 val 中的后续语句使用。
        iter_num = iter_num + 1
        # 更新train_loss（train_loss）：计算或取得 loss.item() * image_batch.shape[0]，供当前 val 中的后续语句使用。
        train_loss += loss.item() * image_batch.shape[0]
        # 更新epoch_samples（epoch_samples）：计算或取得 image_batch.shape[0]，供当前 val 中的后续语句使用。
        epoch_samples += image_batch.shape[0]
    # 检查条件 not epoch_samples；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not epoch_samples:
        # 显式抛出异常 RuntimeError('No training samples processed')，停止当前无效流程，保留报错信息供排查。
        raise RuntimeError('No training samples processed')
    # 设置本轮平均训练损失（epoch_loss）：计算或取得 train_loss / epoch_samples，供当前 val 中的后续语句使用。
    epoch_loss = train_loss / epoch_samples
    # 将本次结果追加到 Loss，保留现有列表记录供后续汇总。
    Loss.append(epoch_loss)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info('EPOCH_TRAIN epoch=%d total_epochs=%d mean_loss=%.8f lr=%.8g samples=%d seconds=%.3f',
                 epoch+1, args.max_epochs, epoch_loss, lr_, epoch_samples, time.monotonic()-epoch_begin)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。

    
    # 设置验证集平均Dice（avg_dcs）：计算或取得 val()，供当前 val 中的后续语句使用。
    val_begin = time.monotonic()
    organ_dice=[]
    avg_dcs = val(organ_out=organ_dice)
    from research_diagnostics import append_epoch
    append_epoch(snapshot_path,epoch+1,['RV','MYO','LV'],organ_dice,scope='validation_author')
        
    # 设置验证集平均Dice（avg_dcs）：计算或取得 float(avg_dcs)，供当前 val 中的后续语句使用。
    avg_dcs = float(avg_dcs)
    logging.info('EPOCH_VAL epoch=%d total_epochs=%d dice=%.6f previous_best=%.6f seconds=%.3f',
                 epoch+1, args.max_epochs, avg_dcs, Best_dcs, time.monotonic()-val_begin)
    # 设置save_model_path（save_model_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    save_model_path = os.path.join(snapshot_path, 'best.pth')
    # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
    save_checkpoint = lambda path: torch.save(net.state_dict(), path)
    # 检查条件 save_best_if_improved(avg_dcs, Best_dcs, save_checkpoint, save_model_path)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if save_best_if_improved(avg_dcs, Best_dcs, save_checkpoint, save_model_path):
        # 设置历史最高验证Dice（Best_dcs）：计算或取得 float(avg_dcs)，供当前 val 中的后续语句使用。
        Best_dcs = float(avg_dcs)
        # 设置best_epoch（best_epoch）：计算或取得 epoch + 1，供当前 val 中的后续语句使用。
        best_epoch = epoch + 1
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info('ACDC_BEST epoch=%d dice=%.8f author_threshold_exceeded=%s checkpoint=%s',
                     best_epoch, Best_dcs, Best_dcs > 0.8, save_model_path)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
	
        # 不在训练中查看测试集指标。
    # 检查条件 acdc_topn is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
    if acdc_topn is not None:
        # 设置event（event）：计算或取得 acdc_topn.observe(epoch + 1, avg_dcs, epoch_loss,，供当前 val 中的后续语句使用。
        event = acdc_topn.observe(epoch + 1, avg_dcs, epoch_loss,
                                  {'valid': {'mean_dice': avg_dcs, 'count': len(valloader)}},
                                  save_checkpoint)
        # 检查条件 event is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
        if event is not None:
            # 设置message（message）：计算或取得 'ACDC_TOPN_ENTER epoch={} dice={:.8f} rank={} checkpoint={} evicted_deleted={}'.format(，供当前 val 中的后续语句使用。
            message = 'ACDC_TOPN_ENTER epoch={} dice={:.8f} rank={} checkpoint={} evicted_deleted={}'.format(
                epoch + 1, avg_dcs, event['rank_on_entry'], event['checkpoint'], event['evicted_checkpoints'])
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info(message)
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。


    # 检查条件 epoch >= args.max_epochs - 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if epoch >= args.max_epochs - 1:
        # 检查条件 args.save_last；仅条件成立时进入下方分支，否则继续检查后续分支。
        if args.save_last:
            # 设置save_model_path（save_model_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            save_model_path = os.path.join(snapshot_path, 'last.pth')
            # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
            torch.save(net.state_dict(), save_model_path)
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info("save model to {}".format(save_model_path))
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info('ACDC_FINAL_BEST epoch=%s dice=%.8f author_threshold_exceeded=%s',
                     best_epoch, Best_dcs, Best_dcs > 0.8)
        # 设置threshold_met（threshold_met）：计算或取得 should_enter_topk(Best_dcs, [], args.acdc_topk_size, args.acdc_topk_dice_threshold)，供当前 val 中的后续语句使用。
        threshold_met = should_enter_topk(Best_dcs, [], args.acdc_topk_size, args.acdc_topk_dice_threshold)
        # 设置message（message）：计算或取得 'ACDC_TOPN_FINAL enabled={} entries={} threshold_percent={} threshold_met={} best_epoch={} best_dice={:.8f} best_checkpo，供当前 val 中的后续语句使用。
        message = 'ACDC_TOPN_FINAL enabled={} entries={} threshold_percent={} threshold_met={} best_epoch={} best_dice={:.8f} best_checkpoint=best.pth'.format(
            args.acdc_topk_enabled, len(acdc_topn.board) if acdc_topn is not None else 0,
            args.acdc_topk_dice_threshold, threshold_met, best_epoch, Best_dcs)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info(message)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        # 调用 iterator.close，执行当前 val 所需的操作；参数决定处理对象和行为。
        # 终止当前循环，不再处理后续元素。
        break
