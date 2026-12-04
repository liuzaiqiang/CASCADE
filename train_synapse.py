# 从 lib.project_paths 引入 SYNAPSE_ROOT，供本文件的train_synapse.py逻辑调用。
from lib.project_paths import SYNAPSE_ROOT
# 导入 argparse，使后续代码可以访问对应库的接口。
import argparse
# 导入 logging，使后续代码可以访问对应库的接口。
import logging
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 random，使后续代码可以访问对应库的接口。
import random
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.backends.cudnn as cudnn，使后续代码可以访问对应库的接口。
import torch.backends.cudnn as cudnn

# 从 lib.networks 引入 TransCASCADE, PVT_CASCADE，供本文件的train_synapse.py逻辑调用。
from lib.networks import TransCASCADE, PVT_CASCADE
# 从 lib.cnn_vit_backbone 引入 CONFIGS as CONFIGS_ViT_seg，供本文件的train_synapse.py逻辑调用。
from lib.cnn_vit_backbone import CONFIGS as CONFIGS_ViT_seg
# 从 trainer 引入 trainer_synapse，供本文件的train_synapse.py逻辑调用。
from trainer import trainer_synapse


# 设置命令行参数解析器（parser）：计算或取得 argparse.ArgumentParser()，供当前 train_synapse.py 中的后续语句使用。
parser = argparse.ArgumentParser()
# 注册命令行选项 --root_path；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--root_path', type=str,
                    # 设置default（default）：计算或取得 str(SYNAPSE_ROOT / 'train_npz'), help='root dir for data')，供当前 train_synapse.py 中的后续语句使用。
                    default=str(SYNAPSE_ROOT / 'train_npz'), help='root dir for data')
# 注册命令行选项 --volume_path；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--volume_path', type=str,
                    # 设置default（default）：计算或取得 str(SYNAPSE_ROOT / 'test_vol_h5'), help='root dir for validation volume data')，供当前 train_synapse.py 中的后续语句使用。
                    default=str(SYNAPSE_ROOT / 'test_vol_h5'), help='root dir for validation volume data')
# 注册命令行选项 --dataset；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--dataset', type=str,
                    # 设置default（default）：计算或取得 'Synapse', help='experiment_name')，供当前 train_synapse.py 中的后续语句使用。
                    default='Synapse', help='experiment_name')
# 注册命令行选项 --list_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--list_dir', type=str,
                    # 设置default（default）：计算或取得 str(SYNAPSE_ROOT / 'lists' / 'lists_Synapse'), help='list dir')，供当前 train_synapse.py 中的后续语句使用。
                    default=str(SYNAPSE_ROOT / 'lists' / 'lists_Synapse'), help='list dir')
# 注册命令行选项 --num_classes；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--num_classes', type=int,
                    # 设置default（default）：计算或取得 9, help='output channel of network')，供当前 train_synapse.py 中的后续语句使用。
                    default=9, help='output channel of network')
# 注册命令行选项 --max_iterations；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--max_iterations', type=int,
                    # 设置default（default）：计算或取得 30000, help='maximum epoch number to train')，供当前 train_synapse.py 中的后续语句使用。
                    default=30000, help='maximum epoch number to train')
# 注册命令行选项 --max_epochs；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--max_epochs', type=int,
                    # 设置default（default）：计算或取得 150, help='maximum epoch number to train')，供当前 train_synapse.py 中的后续语句使用。
                    default=150, help='maximum epoch number to train')
# 注册命令行选项 --batch_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--batch_size', type=int,
                    # 设置default（default）：计算或取得 24, help='batch_size per gpu')，供当前 train_synapse.py 中的后续语句使用。
                    default=24, help='batch_size per gpu')
# 注册命令行选项 --n_gpu；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
# 注册命令行选项 --deterministic；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--deterministic', type=int,  default=1,
                    # 设置help（help）：计算或取得 'whether use deterministic training')，供当前 train_synapse.py 中的后续语句使用。
                    help='whether use deterministic training')
# 注册命令行选项 --base_lr；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--base_lr', type=float,  default=0.0001,
                    # 设置help（help）：计算或取得 'segmentation network learning rate')，供当前 train_synapse.py 中的后续语句使用。
                    help='segmentation network learning rate')
# 注册命令行选项 --img_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--img_size', type=int,
                    # 设置default（default）：计算或取得 224, help='input patch size of network input')，供当前 train_synapse.py 中的后续语句使用。
                    default=224, help='input patch size of network input')
# 注册命令行选项 --seed；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--seed', type=int,
                    # 设置default（default）：计算或取得 2222, help='random seed')，供当前 train_synapse.py 中的后续语句使用。
                    default=2222, help='random seed')
# 注册命令行选项 --n_skip；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--n_skip', type=int,
                    # 设置default（default）：计算或取得 3, help='using number of skip-connect, default is num')，供当前 train_synapse.py 中的后续语句使用。
                    default=3, help='using number of skip-connect, default is num')
# 注册命令行选项 --vit_name；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--vit_name', type=str,
                    # 设置default（default）：计算或取得 'R50-ViT-B_16', help='select one vit model')，供当前 train_synapse.py 中的后续语句使用。
                    default='R50-ViT-B_16', help='select one vit model')
# 注册命令行选项 --vit_patches_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--vit_patches_size', type=int,
                    # 设置default（default）：计算或取得 16, help='vit_patches_size, default is 16')，供当前 train_synapse.py 中的后续语句使用。
                    default=16, help='vit_patches_size, default is 16')
# 注册命令行选项 --model_variant；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--model_variant', choices=['PVT-CASCADE', 'TransCASCADE'], default='TransCASCADE')
# 注册命令行选项 --pretrained_weight；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--pretrained_weight', default=None)
# 注册命令行选项 --num_workers；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--num_workers', type=int, default=8)
# 注册命令行选项 --output_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--output_dir', default=None)
# 从 utils.synapse_candidate_selection 引入 validate_topk_config，供本文件的train_synapse.py逻辑调用。
from utils.synapse_candidate_selection import validate_topk_config
# 注册命令行选项 --synapse_topk_enabled；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--synapse_topk_enabled', type=int, choices=[0, 1], default=1)
# 注册命令行选项 --synapse_topk_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--synapse_topk_size', '--top_n', dest='synapse_topk_size', type=int, default=6)
# 注册命令行选项 --synapse_topk_dice_threshold；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--synapse_topk_dice_threshold', type=float, default=0.0, help='Dice percentage [0,100]')
# 注册命令行选项 --save_last；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--save_last', type=int, choices=[0, 1], default=1)
# 注册命令行选项 --max_train_batches；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--max_train_batches', type=int, default=0)
# 注册命令行选项 --max_valid_cases；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--max_valid_cases', type=int, default=0)
# 注册命令行选项 --smoke_test；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--smoke_test', action='store_true')
# 设置解析后的运行参数（args）：解析实际命令行参数；运行时显式参数覆盖默认配置。
args = parser.parse_args()


# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":
    # 检查条件 not args.deterministic；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not args.deterministic:
        # 设置cudnn.benchmark（cudnn.benchmark）：计算或取得 True，供当前 train_synapse.py 中的后续语句使用。
        cudnn.benchmark = True
        # 设置cudnn.deterministic（cudnn.deterministic）：计算或取得 False，供当前 train_synapse.py 中的后续语句使用。
        cudnn.deterministic = False
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置cudnn.benchmark（cudnn.benchmark）：计算或取得 False，供当前 train_synapse.py 中的后续语句使用。
        cudnn.benchmark = False
        # 设置cudnn.deterministic（cudnn.deterministic）：计算或取得 True，供当前 train_synapse.py 中的后续语句使用。
        cudnn.deterministic = True
    
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    random.seed(args.seed)
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    np.random.seed(args.seed)
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    torch.manual_seed(args.seed)
    # 调用 torch.cuda.manual_seed，执行当前 train_synapse.py 所需的操作；参数决定处理对象和行为。
    torch.cuda.manual_seed(args.seed)
    
    
    # 设置dataset_name（dataset_name）：计算或取得 args.dataset，供当前 train_synapse.py 中的后续语句使用。
    dataset_name = args.dataset
    # 设置dataset_config（dataset_config）：初始化容器，随后按需要填充数据或记录。
    dataset_config = {
        'Synapse': {
            'root_path': args.root_path,
            'volume_path': args.volume_path,
            'list_dir': args.list_dir,
            'num_classes': args.num_classes,
            'z_spacing': 1,
        },
    }
    # 设置args.num_classes（args.num_classes）：计算或取得 dataset_config[dataset_name]['num_classes']，供当前 train_synapse.py 中的后续语句使用。
    args.num_classes = dataset_config[dataset_name]['num_classes']
    # 设置args.root_path（args.root_path）：计算或取得 dataset_config[dataset_name]['root_path']，供当前 train_synapse.py 中的后续语句使用。
    args.root_path = dataset_config[dataset_name]['root_path']
    # 设置args.volume_path（args.volume_path）：计算或取得 dataset_config[dataset_name]['volume_path']，供当前 train_synapse.py 中的后续语句使用。
    args.volume_path = dataset_config[dataset_name]['volume_path']
    # 设置args.z_spacing（args.z_spacing）：计算或取得 dataset_config[dataset_name]['z_spacing']，供当前 train_synapse.py 中的后续语句使用。
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    # 设置args.list_dir（args.list_dir）：计算或取得 dataset_config[dataset_name]['list_dir']，供当前 train_synapse.py 中的后续语句使用。
    args.list_dir = dataset_config[dataset_name]['list_dir']
    # 从 lib.synapse_splits 引入 check_splits，供本文件的train_synapse.py逻辑调用。
    from lib.synapse_splits import check_splits
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print('Patient splits:', check_splits(args.list_dir, args.root_path, args.volume_path))
    # 原作者协议：18个病例训练，12个test_vol病例逐轮评价并选best；不另拆验证集。
    # 设置args.selection_split（args.selection_split）：计算或取得 'test_vol'，供当前 train_synapse.py 中的后续语句使用。
    args.selection_split = 'test_vol'
    # 设置args.monitor_split（args.monitor_split）：计算或取得 'test_vol'，供当前 train_synapse.py 中的后续语句使用。
    args.monitor_split = 'test_vol'
    # 设置args.selection_protocol（args.selection_protocol）：计算或取得 'author_18_train_12_test_reused_for_selection'，供当前 train_synapse.py 中的后续语句使用。
    args.selection_protocol = 'author_18_train_12_test_reused_for_selection'
    # 设置args.is_pretrain（args.is_pretrain）：计算或取得 True，供当前 train_synapse.py 中的后续语句使用。
    args.is_pretrain = True
    # 设置args.exp（args.exp）：计算或取得 args.model_variant + '_' + dataset_name + str(args.img_size)，供当前 train_synapse.py 中的后续语句使用。
    args.exp = args.model_variant + '_' + dataset_name + str(args.img_size)
    # 从 lib.experiment_paths 引入 reserve, record，供本文件的train_synapse.py逻辑调用。
    from lib.experiment_paths import reserve, record
    # 检查条件 args.num_classes != 9 or args.img_size % 32；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.num_classes != 9 or args.img_size % 32:
        # 显式抛出异常 ValueError("Synapse requires nine classes and size divisible by 32")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Synapse requires nine classes and size divisible by 32")
    # 调用 validate_topk_config，执行当前 train_synapse.py 所需的操作；参数决定处理对象和行为。
    validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size, args.synapse_topk_dice_threshold)
    # 检查条件 (args.max_train_batches or args.max_valid_cases) and not args.smoke_test；仅条件成立时进入下方分支，否则继续检查后续分支。
    if (args.max_train_batches or args.max_valid_cases) and not args.smoke_test:
        # 显式抛出异常 ValueError("Batch/case limits require --smoke_test")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Batch/case limits require --smoke_test")
    # 检查条件 args.n_gpu != 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.n_gpu != 1:
        # 显式抛出异常 ValueError("Multi-GPU reproduction not yet verified; use n_gpu=1")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Multi-GPU reproduction not yet verified; use n_gpu=1")
    # 检查条件 not torch.cuda.is_available()；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not torch.cuda.is_available():
        # 显式抛出异常 RuntimeError("CUDA required for this legacy trainer")，停止当前无效流程，保留报错信息供排查。
        raise RuntimeError("CUDA required for this legacy trainer")
    # 检查条件 args.smoke_test；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.smoke_test:
        # 有限病例冒烟不允许产生正式榜单候选，实际配置写入config.json。
        # 设置args.synapse_topk_enabled（args.synapse_topk_enabled）：计算或取得 0，供当前 train_synapse.py 中的后续语句使用。
        args.synapse_topk_enabled = 0
        # 设置args.max_epochs（args.max_epochs）：计算或取得 1，供当前 train_synapse.py 中的后续语句使用。
        args.max_epochs = 1
        # 设置args.max_train_batches（args.max_train_batches）：计算或取得 args.max_train_batches or 2，供当前 train_synapse.py 中的后续语句使用。
        args.max_train_batches = args.max_train_batches or 2
        # 设置args.max_valid_cases（args.max_valid_cases）：计算或取得 args.max_valid_cases or 1，供当前 train_synapse.py 中的后续语句使用。
        args.max_valid_cases = args.max_valid_cases or 1
    # 设置本次实验权重目录（snapshot_path）：计算或取得 reserve("SMOKE_TEST" if args.smoke_test else "Synapse", "Synapse",，供当前 train_synapse.py 中的后续语句使用。
    snapshot_path = reserve("SMOKE_TEST" if args.smoke_test else "Synapse", "Synapse",
                            args.model_variant, args.img_size, args.batch_size, args.max_epochs,
                            args.base_lr, args.seed, args.output_dir,
                            # 设置encoder（encoder）：计算或取得 'pvt_v2_b2' if args.model_variant == 'PVT-CASCADE' else args.vit_name,，供当前 train_synapse.py 中的后续语句使用。
                            encoder='pvt_v2_b2' if args.model_variant == 'PVT-CASCADE' else args.vit_name,
                            # 设置n_skip（n_skip）：计算或取得 args.n_skip if args.model_variant == 'TransCASCADE' else None,，供当前 train_synapse.py 中的后续语句使用。
                            n_skip=args.n_skip if args.model_variant == 'TransCASCADE' else None,
                            # 设置patch_size（patch_size）：计算或取得 args.vit_patches_size if args.model_variant == 'TransCASCADE' else None)，供当前 train_synapse.py 中的后续语句使用。
                            patch_size=args.vit_patches_size if args.model_variant == 'TransCASCADE' else None)
    # 从 lib.project_paths 引入 PVT_WEIGHT，供本文件的train_synapse.py逻辑调用。
    from lib.project_paths import PVT_WEIGHT
    # 设置actual_pretrained（actual_pretrained）：计算或取得 args.pretrained_weight or (PVT_WEIGHT if args.model_variant == 'PVT-CASCADE' else CONFIGS_ViT_seg[args.vit_name].pretrai，供当前 train_synapse.py 中的后续语句使用。
    actual_pretrained = args.pretrained_weight or (PVT_WEIGHT if args.model_variant == 'PVT-CASCADE' else CONFIGS_ViT_seg[args.vit_name].pretrained_path)
    # 调用 record，执行当前 train_synapse.py 所需的操作；参数决定处理对象和行为。
    record(snapshot_path, args, family='synapse', pretrained=actual_pretrained)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("RUN_OUTPUT:", snapshot_path, flush=True)
    # 设置ViT配置（config_vit）：计算或取得 CONFIGS_ViT_seg[args.vit_name]，供当前 train_synapse.py 中的后续语句使用。
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    # 设置config_vit.n_classes（config_vit.n_classes）：计算或取得 args.num_classes，供当前 train_synapse.py 中的后续语句使用。
    config_vit.n_classes = args.num_classes
    # 设置config_vit.n_skip（config_vit.n_skip）：计算或取得 args.n_skip，供当前 train_synapse.py 中的后续语句使用。
    config_vit.n_skip = args.n_skip
    # 设置config_vit.patches.size（config_vit.patches.size）：计算或取得 (args.vit_patches_size, args.vit_patches_size)，供当前 train_synapse.py 中的后续语句使用。
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    # 检查条件 args.vit_name.find('R50') != -1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.vit_name.find('R50') != -1:
        # 设置config_vit.patches.grid（config_vit.patches.grid）：计算或取得 (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))，供当前 train_synapse.py 中的后续语句使用。
        config_vit.patches.grid = (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))
    # 检查条件 args.model_variant == 'PVT-CASCADE'；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.model_variant == 'PVT-CASCADE':
        # 设置分割网络（net）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
        net = PVT_CASCADE(n_class=args.num_classes, pretrained_path=args.pretrained_weight).cuda()
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置分割网络（net）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
        net = TransCASCADE(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()
        # 从 lib.file_load_audit 引入 audit_load，供本文件的train_synapse.py逻辑调用。
        from lib.file_load_audit import audit_load
        # 进入上下文 audit_load('encoder_pretrained', actual_pretrained, encoder=args.vit_name, loader='ViT load_from')；退出时由上下文管理器负责释放资源或恢复状态。
        with audit_load('encoder_pretrained', actual_pretrained, encoder=args.vit_name, loader='ViT load_from'):
            # 进入上下文 np.load(args.pretrained_weight or config_vit.pretrained_path, allow_pickle=False) as weights；退出时由上下文管理器负责释放资源或恢复状态。
            with np.load(args.pretrained_weight or config_vit.pretrained_path, allow_pickle=False) as weights:
                # 调用 net.load_from，执行当前 train_synapse.py 所需的操作；参数决定处理对象和行为。
                net.load_from(weights=weights)
    #net = PVT_CASCADE(n_class=config_vit.n_classes).cuda() # model initialization for PVT-CASCADE. comment above two lines if use PVT-CASCADE

    # 设置trainer（trainer）：初始化容器，随后按需要填充数据或记录。
    trainer = {'Synapse': trainer_synapse,}
    trainer[dataset_name](args, net, snapshot_path)
