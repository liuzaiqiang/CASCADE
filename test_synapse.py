# 从 lib.project_paths 引入 SYNAPSE_ROOT，供本文件的test_synapse.py逻辑调用。
from lib.project_paths import SYNAPSE_ROOT
# 导入 argparse，使后续代码可以访问对应库的接口。
import argparse
# 导入 logging，使后续代码可以访问对应库的接口。
import logging
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 random，使后续代码可以访问对应库的接口。
import random
# 导入 sys，使后续代码可以访问对应库的接口。
import sys
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.backends.cudnn as cudnn，使后续代码可以访问对应库的接口。
import torch.backends.cudnn as cudnn
# 导入 torch.nn as nn，使后续代码可以访问对应库的接口。
import torch.nn as nn
# 从 torch.utils.data 引入 DataLoader，供本文件的test_synapse.py逻辑调用。
from torch.utils.data import DataLoader
# 从 tqdm 引入 tqdm，供本文件的test_synapse.py逻辑调用。
from tqdm import tqdm

# 从 utils.dataset_synapse 引入 Synapse_dataset，供本文件的test_synapse.py逻辑调用。
from utils.dataset_synapse import Synapse_dataset
# 从 utils.utils 引入 test_single_volume，供本文件的test_synapse.py逻辑调用。
from utils.utils import test_single_volume
# 从 utils.synapse_metrics 引入 summarize_volume_metrics，供本文件的test_synapse.py逻辑调用。
from utils.synapse_metrics import summarize_volume_metrics

# 从 lib.networks 引入 TransCASCADE, PVT_CASCADE，供本文件的test_synapse.py逻辑调用。
from lib.networks import TransCASCADE, PVT_CASCADE
# 从 lib.cnn_vit_backbone 引入 CONFIGS as CONFIGS_ViT_seg，供本文件的test_synapse.py逻辑调用。
from lib.cnn_vit_backbone import CONFIGS as CONFIGS_ViT_seg

# 设置命令行参数解析器（parser）：计算或取得 argparse.ArgumentParser()，供当前 test_synapse.py 中的后续语句使用。
parser = argparse.ArgumentParser()
# 注册命令行选项 --volume_path；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--volume_path', type=str,
                    # 设置default（default）：计算或取得 str(SYNAPSE_ROOT / 'test_vol_h5'), help='root dir for validation volume data')，供当前 test_synapse.py 中的后续语句使用。
                    default=str(SYNAPSE_ROOT / 'test_vol_h5'), help='root dir for validation volume data')
# 注册命令行选项 --dataset；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--dataset', type=str,
                    # 设置default（default）：计算或取得 'Synapse', help='experiment_name')，供当前 test_synapse.py 中的后续语句使用。
                    default='Synapse', help='experiment_name')
# 注册命令行选项 --num_classes；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--num_classes', type=int,
                    # 设置default（default）：计算或取得 9, help='output channel of network')，供当前 test_synapse.py 中的后续语句使用。
                    default=9, help='output channel of network')
# 注册命令行选项 --list_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--list_dir', type=str,
                    # 设置default（default）：计算或取得 str(SYNAPSE_ROOT / 'lists' / 'lists_Synapse'), help='list dir')，供当前 test_synapse.py 中的后续语句使用。
                    default=str(SYNAPSE_ROOT / 'lists' / 'lists_Synapse'), help='list dir')

# 注册命令行选项 --max_iterations；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--max_iterations', type=int,default=30000, help='maximum epoch number to train')
# 注册命令行选项 --max_epochs；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--max_epochs', type=int, default=150, help='maximum epoch number to train')
# 注册命令行选项 --batch_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--batch_size', type=int, default=24,
                    # 设置help（help）：计算或取得 'batch_size per gpu')，供当前 test_synapse.py 中的后续语句使用。
                    help='batch_size per gpu')
# 注册命令行选项 --img_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
# 注册命令行选项 --is_savenii；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--is_savenii', action="store_true", help='whether to save results during inference')

# 注册命令行选项 --n_skip；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--n_skip', type=int, default=3, help='using number of skip-connect, default is num')
# 注册命令行选项 --vit_name；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16', help='select one vit model')

# 注册命令行选项 --test_save_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--test_save_dir', type=str, default='predictions', help='saving prediction as nii!')
# 注册命令行选项 --deterministic；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
# 注册命令行选项 --base_lr；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--base_lr', type=float,  default=0.0001, help='segmentation network learning rate')
# 注册命令行选项 --seed；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--seed', type=int, default=2222, help='random seed')
# 注册命令行选项 --vit_patches_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--vit_patches_size', type=int, default=16, help='vit_patches_size, default is 16')
# 注册命令行选项 --model_variant；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--model_variant', choices=['PVT-CASCADE', 'TransCASCADE'], default='TransCASCADE')
# 注册命令行选项 --pretrained_weight；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--pretrained_weight', default=None)
# 注册命令行选项 --checkpoint；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--checkpoint', required=True)
# 注册命令行选项 --eval_split；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--eval_split', choices=['test_vol'], default='test_vol')
# 注册命令行选项 --output_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--output_dir', default=None)
# 注册命令行选项 --max_cases；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--max_cases', type=int, default=0)
# 注册命令行选项 --smoke_test；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--smoke_test', action='store_true', help='Explicit limited interface test of a smoke checkpoint; not a formal result')
# 注册命令行选项 --save_png；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
parser.add_argument('--save_png', action='store_true')
parser.add_argument('--check_only', action='store_true', help='Validate command, checkpoint metadata and data paths without inference')
parser.add_argument('--test_num_workers', type=int, default=0, help='Standalone volume loader workers; 0 avoids full-volume shared memory transfer')
# 设置解析后的运行参数（args）：解析实际命令行参数；运行时显式参数覆盖默认配置。
args = parser.parse_args()

# 调用 if，执行当前 test_synapse.py 所需的操作；参数决定处理对象和行为。
if(args.num_classes == 14):
    # 设置classes（classes）：计算或取得 ['spleen', 'right kidney', 'left kidney', 'gallbladder', 'esophagus', 'liver', 'stomach', 'aorta', 'inferior vena cava',，供当前 test_synapse.py 中的后续语句使用。
    classes = ['spleen', 'right kidney', 'left kidney', 'gallbladder', 'esophagus', 'liver', 'stomach', 'aorta', 'inferior vena cava', 'portal vein and splenic vein', 'pancreas', 'right adrenal gland', 'left adrenal gland']
# 上述条件不成立时执行此备用分支。
else:
    # 原作者14类压缩协议顺序（不适用于当前公共9类数据）：
    # classes = ['spleen', 'right kidney', 'left kidney', 'gallbladder', 'pancreas', 'liver', 'stomach', 'aorta']
    # 设置classes（classes）：计算或取得 ['aorta', 'gallbladder', 'left kidney', 'right kidney', 'liver', 'pancreas', 'spleen', 'stomach']，供当前 test_synapse.py 中的后续语句使用。
    classes = ['aorta', 'gallbladder', 'left kidney', 'right kidney', 'liver', 'pancreas', 'spleen', 'stomach']

# 评估或权重更新辅助操作不构建梯度图，减少显存占用并避免无意反向传播。
@torch.no_grad()
# 定义 inference 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def inference(args, model, test_save_path=None):
    # 设置db_test（db_test）：计算或取得 args.Dataset(base_dir=args.volume_path, split=args.eval_split, list_dir=args.list_dir, nclass=args.num_classes)，供当前 inference 中的后续语句使用。
    db_test = args.Dataset(base_dir=args.volume_path, split=args.eval_split, list_dir=args.list_dir, nclass=args.num_classes)
    # 设置testloader（testloader）：构造数据加载器，按配置批量读取样本；shuffle、worker及batch_size决定读取方式。
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=args.test_num_workers)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info("{} test iterations per epoch".format(len(testloader)))
    # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
    model.eval()
    # 设置评估指标累计值（metric_list）：计算或取得 []，供当前 inference 中的后续语句使用。
    metric_list = []
    # 设置rows（rows）：计算或取得 []，供当前 inference 中的后续语句使用。
    rows = []
    # 遍历 tqdm(enumerate(testloader))，每次将当前元素绑定给 i_batch, sampled_batch，然后执行循环体。
    for i_batch, sampled_batch in enumerate(testloader):
        # 设置h, w（h, w）：计算或取得 sampled_batch["image"].size()[2:]，供当前 inference 中的后续语句使用。
        # 设置image, label, case_name（image, label, case_name）：计算或取得 sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]，供当前 inference 中的后续语句使用。
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        # 设置当前病例指标（metric_i）：计算或取得 test_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],，供当前 inference 中的后续语句使用。
        logging.info('TEST_CASE_START index=%d/%d case=%s shape=%s', i_batch+1, len(testloader), case_name, tuple(image.shape))
        metric_i = test_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                      # 设置test_save_path（test_save_path）：计算或取得 test_save_path, case=case_name, z_spacing=1, save_png=args.save_png)，供当前 inference 中的后续语句使用。
                                      test_save_path=test_save_path, case=case_name, z_spacing=1, save_png=args.save_png, progress=True)
        # 将本次结果追加到 metric_list，保留现有列表记录供后续汇总。
        metric_list.append(np.array(metric_i))
        # 遍历 zip(classes, metric_i)，每次将当前元素绑定给 organ, values，然后执行循环体。
        for organ, values in zip(classes, metric_i):
            # 将本次结果追加到 rows，保留现有列表记录供后续汇总。
            rows.append([case_name, organ, *values])
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info('idx %d case %s mean_dice %f mean_hd95 %f, mean_jacard %f mean_asd %f' % (i_batch, case_name, np.mean(metric_i, axis=0)[0], np.mean(metric_i, axis=0)[1], np.mean(metric_i, axis=0)[2], np.mean(metric_i, axis=0)[3]))
        # 检查条件 args.max_cases and len(metric_list) >= args.max_cases；仅条件成立时进入下方分支，否则继续检查后续分支。
        if args.max_cases and len(metric_list) >= args.max_cases:
            # 终止当前循环，不再处理后续元素。
            break
    # 导入 csv，使后续代码可以访问对应库的接口。
    import csv
    # 检查条件 test_save_path；仅条件成立时进入下方分支，否则继续检查后续分支。
    if test_save_path:
        # 进入上下文 open(os.path.join(test_save_path, 'case_metrics.csv'), 'w', newline='', encoding='utf-8') as stream；退出时由上下文管理器负责释放资源或恢复状态。
        with open(os.path.join(test_save_path, 'case_metrics.csv'), 'w', newline='', encoding='utf-8') as stream:
            # 设置writer（writer）：计算或取得 csv.writer(stream)，供当前 inference 中的后续语句使用。
            writer = csv.writer(stream)
            # 调用 writer.writerow，执行当前 inference 所需的操作；参数决定处理对象和行为。
            writer.writerow(['case', 'organ', 'dice', 'hd95_grid', 'iou', 'assd_grid'])
            # 调用 writer.writerows，执行当前 inference 所需的操作；参数决定处理对象和行为。
            writer.writerows(rows)
    # 设置metric_list, overall, valid_counts（metric_list, overall, valid_counts）：计算或取得 summarize_volume_metrics(metric_list, args.num_classes)，供当前 inference 中的后续语句使用。
    metric_list, overall, valid_counts = summarize_volume_metrics(metric_list, args.num_classes)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info('Valid per-class metric counts: %s', valid_counts.tolist())
    # 遍历 range(1, args.num_classes)，每次将当前元素绑定给 i，然后执行循环体。
    for i in range(1, args.num_classes):
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info('Mean class (%d) %s mean_dice %f mean_hd95 %f, mean_jacard %f mean_asd %f' % (i, classes[i-1], metric_list[i-1][0], metric_list[i-1][1], metric_list[i-1][2], metric_list[i-1][3]))
    # 设置当前评估Dice（performance）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    performance = np.mean(metric_list, axis=0)[0]
    # 设置mean_hd95（mean_hd95）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    # 设置mean_jacard（mean_jacard）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    mean_jacard = np.mean(metric_list, axis=0)[2]
    # 设置mean_asd（mean_asd）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    mean_asd = np.mean(metric_list, axis=0)[3]
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info('Testing performance in best val model: mean_dice : %f mean_hd95 : %f, mean_jacard : %f mean_asd : %f' % (performance, mean_hd95, mean_jacard, mean_asd))
    # 结束当前函数并将 "Testing Finished!" 返回调用者，作为后续计算或判断的输入。
    return "Testing Finished!"


# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":

    # 检查条件 not args.deterministic；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not args.deterministic:
        # 设置cudnn.benchmark（cudnn.benchmark）：计算或取得 True，供当前 inference 中的后续语句使用。
        cudnn.benchmark = True
        # 设置cudnn.deterministic（cudnn.deterministic）：计算或取得 False，供当前 inference 中的后续语句使用。
        cudnn.deterministic = False
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置cudnn.benchmark（cudnn.benchmark）：计算或取得 False，供当前 inference 中的后续语句使用。
        cudnn.benchmark = False
        # 设置cudnn.deterministic（cudnn.deterministic）：计算或取得 True，供当前 inference 中的后续语句使用。
        cudnn.deterministic = True
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    random.seed(args.seed)
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    np.random.seed(args.seed)
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    torch.manual_seed(args.seed)
    # 调用 torch.cuda.manual_seed，执行当前 inference 所需的操作；参数决定处理对象和行为。
    torch.cuda.manual_seed(args.seed)

    # 设置dataset_config（dataset_config）：初始化容器，随后按需要填充数据或记录。
    dataset_config = {
        'Synapse': {
            'Dataset': Synapse_dataset,
            'volume_path': args.volume_path,
            'list_dir': args.list_dir,
            'num_classes': args.num_classes,
            'z_spacing': 1,
        },
    }
    # 设置dataset_name（dataset_name）：计算或取得 args.dataset，供当前 inference 中的后续语句使用。
    dataset_name = args.dataset
    if dataset_name not in dataset_config:
        parser.error('Synapse test requires --dataset Synapse')
    if args.test_num_workers < 0 or args.img_size <= 0 or args.vit_patches_size <= 0:
        parser.error('Invalid test workers, image size or patch size')
    # 设置args.num_classes（args.num_classes）：计算或取得 dataset_config[dataset_name]['num_classes']，供当前 inference 中的后续语句使用。
    args.num_classes = dataset_config[dataset_name]['num_classes']
    # 设置args.volume_path（args.volume_path）：计算或取得 dataset_config[dataset_name]['volume_path']，供当前 inference 中的后续语句使用。
    args.volume_path = dataset_config[dataset_name]['volume_path']
    # 设置args.Dataset（args.Dataset）：计算或取得 dataset_config[dataset_name]['Dataset']，供当前 inference 中的后续语句使用。
    args.Dataset = dataset_config[dataset_name]['Dataset']
    # 设置args.list_dir（args.list_dir）：计算或取得 dataset_config[dataset_name]['list_dir']，供当前 inference 中的后续语句使用。
    args.list_dir = dataset_config[dataset_name]['list_dir']
    # 设置args.z_spacing（args.z_spacing）：计算或取得 dataset_config[dataset_name]['z_spacing']，供当前 inference 中的后续语句使用。
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    # 设置args.is_pretrain（args.is_pretrain）：计算或取得 True，供当前 inference 中的后续语句使用。
    args.is_pretrain = True

    # name the same snapshot defined in train script!
    # 设置args.exp（args.exp）：计算或取得 args.model_variant + '_' + dataset_name + str(args.img_size)，供当前 inference 中的后续语句使用。
    args.exp = args.model_variant + '_' + dataset_name + str(args.img_size)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 "model_pth/{}/{}".format(args.exp, args.model_variant)，供当前 inference 中的后续语句使用。
    snapshot_path = "model_pth/{}/{}".format(args.exp, args.model_variant)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    # 更新本次实验权重目录（snapshot_path）：计算或取得 '_' + args.vit_name，供当前 inference 中的后续语句使用。
    snapshot_path += '_' + args.vit_name
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_skip' + str(args.n_skip)，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_skip' + str(args.n_skip)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_' + str(args.max_iterations)[0:2] + 'k' if args.max_iterations != 30000 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_' + str(args.max_iterations)[0:2] + 'k' if args.max_iterations != 30000 else snapshot_path
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path+'_bs'+str(args.batch_size)，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_'+str(args.img_size)，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path

    # 设置ViT配置（config_vit）：计算或取得 CONFIGS_ViT_seg[args.vit_name]，供当前 inference 中的后续语句使用。
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    # 设置config_vit.n_classes（config_vit.n_classes）：计算或取得 args.num_classes，供当前 inference 中的后续语句使用。
    config_vit.n_classes = args.num_classes
    # 设置config_vit.n_skip（config_vit.n_skip）：计算或取得 args.n_skip，供当前 inference 中的后续语句使用。
    config_vit.n_skip = args.n_skip
    # 设置config_vit.patches.size（config_vit.patches.size）：计算或取得 (args.vit_patches_size, args.vit_patches_size)，供当前 inference 中的后续语句使用。
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    # 检查条件 args.vit_name.find('R50') !=-1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.vit_name.find('R50') !=-1:
        # 设置config_vit.patches.grid（config_vit.patches.grid）：计算或取得 (int(args.img_size/args.vit_patches_size), int(args.img_size/args.vit_patches_size))，供当前 inference 中的后续语句使用。
        config_vit.patches.grid = (int(args.img_size/args.vit_patches_size), int(args.img_size/args.vit_patches_size))

    # 检查条件 args.model_variant == 'PVT-CASCADE'；仅条件成立时进入下方分支，否则继续检查后续分支。
    from lib.experiment_paths import check_checkpoint
    # 设置snapshot（snapshot）：计算或取得 check_checkpoint(args.checkpoint, {'model_variant': args.model_variant, 'img_size': args.img_size, 'num_classes': args.n，供当前 inference 中的后续语句使用。
    from lib.test_preflight import validate_checkpoint_file, validate_volume_files, validate_output
    args.checkpoint = str(validate_checkpoint_file(args.checkpoint))
    snapshot = check_checkpoint(args.checkpoint, {'model_variant': args.model_variant, 'img_size': args.img_size, 'num_classes': args.num_classes})
    # 检查条件 args.model_variant == 'TransCASCADE'；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.model_variant == 'TransCASCADE':
        # 调用 check_checkpoint，执行当前 inference 所需的操作；参数决定处理对象和行为。
        check_checkpoint(snapshot, {'vit_name': args.vit_name, 'n_skip': args.n_skip, 'vit_patches_size': args.vit_patches_size})
    # 设置本次实验权重目录（snapshot_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    snapshot_path = os.path.dirname(snapshot)
    # 检查条件 args.eval_split == 'test_vol'；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.eval_split == 'test_vol':
        # 导入 json，使后续代码可以访问对应库的接口。
        import json
        # 从 pathlib 引入 Path，供本文件的inference逻辑调用。
        from pathlib import Path
        # 设置模型或运行配置（config）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
        config = json.loads((Path(snapshot_path) / 'config.json').read_text(encoding='utf-8'))
        # 检查条件 bool(config.get('smoke_test')) != args.smoke_test；仅条件成立时进入下方分支，否则继续检查后续分支。
        if bool(config.get('smoke_test')) != args.smoke_test:
            # 显式抛出异常 ValueError('Smoke checkpoint requires --smoke_test; formal checkpoint must not use smoke mode')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Smoke checkpoint requires --smoke_test; formal checkpoint must not use smoke mode')
        # 检查条件 Path(args.volume_path).resolve() != Path(config['volume_path']).resolve()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if Path(args.volume_path).resolve() != Path(config['volume_path']).resolve():
            # 显式抛出异常 ValueError('Test volume path differs from recorded training protocol')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Test volume path differs from recorded training protocol')
    # 设置snapshot_name（snapshot_name）：计算或取得 snapshot_path.split('/')[-1]，供当前 inference 中的后续语句使用。
    snapshot_name = snapshot_path.split('/')[-1]

    # 从 datetime 引入 datetime，供本文件的inference逻辑调用。
    from datetime import datetime
    # 检查条件 args.smoke_test；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.smoke_test:
        # 设置args.max_cases（args.max_cases）：计算或取得 args.max_cases or 1，供当前 inference 中的后续语句使用。
        args.max_cases = args.max_cases or 1
        # 检查条件 not 1 <= args.max_cases < 12；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not 1 <= args.max_cases < 12:
            # 显式抛出异常 ValueError('Smoke evaluation requires 1..11 cases')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Smoke evaluation requires 1..11 cases')
        # 检查条件 args.output_dir；仅条件成立时进入下方分支，否则继续检查后续分支。
        if args.output_dir:
            # 显式抛出异常 ValueError('Smoke evaluation uses its own SMOKE_TEST output directory')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Smoke evaluation uses its own SMOKE_TEST output directory')
    # 检查条件 args.max_cases；仅条件成立时进入下方分支，否则继续检查后续分支。
    elif args.max_cases:
        # 显式抛出异常 ValueError('Limited case evaluation is not a full author-protocol test')，停止当前无效流程，保留报错信息供排查。
        raise ValueError('Limited case evaluation is not a full author-protocol test')
    # 设置evaluation_name（evaluation_name）：计算或取得 ('SMOKE_TEST_' if args.smoke_test else '') + args.eval_split，供当前 inference 中的后续语句使用。
    evaluation_name = ('SMOKE_TEST_' if args.smoke_test else '') + args.eval_split
    # 设置test_save_path（test_save_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    test_save_path = args.output_dir or os.path.join(snapshot_path, 'evaluations', evaluation_name + '_' + datetime.now().strftime('%Y%m%d%H%M%S%f'))

    available_cases = validate_volume_files(args.list_dir, args.volume_path, args.eval_split, '.npy.h5', expected=None if args.smoke_test else 12)
    if args.smoke_test and args.max_cases > available_cases:
        parser.error('Smoke case limit exceeds the available cases')
    validate_output(test_save_path)
    if args.check_only:
        print('TEST_PREFLIGHT PASS: command, checkpoint metadata and data paths; model weights not loaded', flush=True)
        sys.exit(0)
    from lib.test_preflight import start_diagnostics
    start_diagnostics()
    print('TEST_STAGE model_build_cpu', flush=True)
    if args.model_variant == 'PVT-CASCADE':
        net = PVT_CASCADE(n_class=args.num_classes, pretrained=False)
    else:
        net = TransCASCADE(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes)


    # 调用 os.makedirs，执行当前 inference 所需的操作；参数决定处理对象和行为。
    os.makedirs(test_save_path, exist_ok=False)
    # 从 lib.experiment_paths 引入 record，供本文件的inference逻辑调用。
    from lib.experiment_paths import record
    # 调用 record，执行当前 inference 所需的操作；参数决定处理对象和行为。
    record(test_save_path, args, phase='test', family='synapse', checkpoint=snapshot)
    # 从 lib.file_load_audit 引入 audit_load，供本文件的inference逻辑调用。
    from lib.file_load_audit import audit_load
    # 进入上下文 audit_load('segmentation_checkpoint', snapshot, purpose='test', strict=True)；退出时由上下文管理器负责释放资源或恢复状态。
    with audit_load('segmentation_checkpoint', snapshot, purpose='test', strict=True):
        # 将checkpoint中的参数映射到模型对应层；strict参数决定是否拒绝缺失或多余参数键。
        net.load_state_dict(torch.load(snapshot, map_location='cpu'), strict=True)
    print('TEST_STAGE checkpoint_loaded_cpu; moving model to CUDA', flush=True)
    net = net.cuda()
    print('TEST_STAGE model_ready_cuda output=' + test_save_path, flush=True)
    # 调用 logging.basicConfig，执行当前 inference 所需的操作；参数决定处理对象和行为。
    logging.basicConfig(filename=os.path.join(test_save_path, "test.log"), level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    # 调用 logging.getLogger，执行当前 inference 所需的操作；参数决定处理对象和行为。
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info(str(args))
    # 检查条件 args.smoke_test；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.smoke_test:
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.warning('SMOKE TEST ONLY: limited cases; not a formal metric result')
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info(snapshot_name)

    # 调用 inference，执行当前 inference 所需的操作；参数决定处理对象和行为。
    inference(args, net, test_save_path)
    logging.info('TEST_FINISHED cases=%s output=%s', args.max_cases or 12, test_save_path)


