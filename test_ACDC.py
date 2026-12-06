# 从 lib.project_paths 引入 ACDC_ROOT, MODEL_OUTPUT_ROOT，供本文件的test_ACDC.py逻辑调用。
from lib.project_paths import ACDC_ROOT, MODEL_OUTPUT_ROOT
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 sys，使后续代码可以访问对应库的接口。
import sys
# 导入 logging，使后续代码可以访问对应库的接口。
import logging
# 导入 argparse，使后续代码可以访问对应库的接口。
import argparse
# 导入 random，使后续代码可以访问对应库的接口。
import random
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 从 torch.utils.data 引入 DataLoader，供本文件的test_ACDC.py逻辑调用。
from torch.utils.data import DataLoader
# 导入 torch.backends.cudnn as cudnn，使后续代码可以访问对应库的接口。
import torch.backends.cudnn as cudnn
# 从 tqdm 引入 tqdm，供本文件的test_ACDC.py逻辑调用。
from tqdm import tqdm

# 从 utils.utils 引入 test_single_volume，供本文件的test_ACDC.py逻辑调用。
from utils.utils import test_single_volume
# 从 utils.dataset_ACDC 引入 ACDCdataset, RandomGenerator，供本文件的test_ACDC.py逻辑调用。
from utils.dataset_ACDC import ACDCdataset, RandomGenerator
# 从 lib.networks 引入 TransCASCADE, PVT_CASCADE，供本文件的test_ACDC.py逻辑调用。
from lib.networks import TransCASCADE, PVT_CASCADE
# 从 lib.cnn_vit_backbone 引入 CONFIGS as CONFIGS_ViT_seg，供本文件的test_ACDC.py逻辑调用。
from lib.cnn_vit_backbone import CONFIGS as CONFIGS_ViT_seg

# 定义 inference 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def inference(args, model, testloader, test_save_path=None):
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info("{} test iterations per epoch".format(len(testloader)))
    # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
    model.eval()
    # 设置评估指标累计值（metric_list）：计算或取得 0.0，供当前 inference 中的后续语句使用。
    metric_list = 0.0
    # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
    with torch.no_grad():
        # 遍历 tqdm(enumerate(testloader))，每次将当前元素绑定给 i_batch, sampled_batch，然后执行循环体。
        for i_batch, sampled_batch in enumerate(testloader):
            # 设置h, w（h, w）：计算或取得 sampled_batch["image"].size()[2:]，供当前 inference 中的后续语句使用。
            # 设置image, label, case_name（image, label, case_name）：计算或取得 sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]，供当前 inference 中的后续语句使用。
            image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
            # 设置当前病例指标（metric_i）：计算或取得 test_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],，供当前 inference 中的后续语句使用。
            logging.info('TEST_CASE_START index=%d/%d case=%s shape=%s', i_batch+1, len(testloader), case_name, tuple(image.shape))
            metric_i = test_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                          # 设置test_save_path（test_save_path）：计算或取得 test_save_path, case=case_name, z_spacing=args.z_spacing)，供当前 inference 中的后续语句使用。
                                          test_save_path=test_save_path, case=case_name, z_spacing=args.z_spacing, progress=True)
            # 更新评估指标累计值（metric_list）：计算或取得 np.array(metric_i)，供当前 inference 中的后续语句使用。
            metric_list += np.array(metric_i)
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info('idx %d case %s mean_dice %f mean_hd95 %f, mean_jacard %f mean_asd %f' % (i_batch, case_name, np.mean(metric_i, axis=0)[0], np.mean(metric_i, axis=0)[1], np.mean(metric_i, axis=0)[2], np.mean(metric_i, axis=0)[3]))
        # 设置评估指标累计值（metric_list）：计算或取得 metric_list / len(testloader)，供当前 inference 中的后续语句使用。
        metric_list = metric_list / len(testloader)
        # 遍历 range(1, args.num_classes)，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(1, args.num_classes):
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info('Mean class (%d) mean_dice %f mean_hd95 %f, mean_jacard %f mean_asd %f' % (i, metric_list[i-1][0], metric_list[i-1][1], metric_list[i-1][2], metric_list[i-1][3]))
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
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info("Testing Finished!")
        # 结束当前函数并将 performance, mean_hd95, mean_jacard, mean_asd 返回调用者，作为后续计算或判断的输入。
        return performance, mean_hd95, mean_jacard, mean_asd
        

# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":

    # 设置命令行参数解析器（parser）：计算或取得 argparse.ArgumentParser()，供当前 inference 中的后续语句使用。
    parser = argparse.ArgumentParser()
    # 注册命令行选项 --batch_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--batch_size", type=int, default=12, help="batch size")
    # 注册命令行选项 --lr；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
    # 注册命令行选项 --max_epochs；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--max_epochs", type=int, default=150)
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
                    # 设置help（help）：计算或取得 'whether use deterministic training')，供当前 inference 中的后续语句使用。
                    help='whether use deterministic training')
    # 注册命令行选项 --seed；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--seed', type=int,
                    # 设置default（default）：计算或取得 2222, help='random seed')，供当前 inference 中的后续语句使用。
                    default=2222, help='random seed')
    # 注册命令行选项 --n_skip；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--n_skip', type=int,
                    # 设置default（default）：计算或取得 3, help='using number of skip-connect, default is num')，供当前 inference 中的后续语句使用。
                    default=3, help='using number of skip-connect, default is num')
    # 注册命令行选项 --vit_name；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--vit_name', type=str,
                    # 设置default（default）：计算或取得 'R50-ViT-B_16', help='select one vit model')，供当前 inference 中的后续语句使用。
                    default='R50-ViT-B_16', help='select one vit model')
    # 注册命令行选项 --vit_patches_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--vit_patches_size', type=int,
                    # 设置default（default）：计算或取得 16, help='vit_patches_size, default is 16')，供当前 inference 中的后续语句使用。
                    default=16, help='vit_patches_size, default is 16')                    
    # 注册命令行选项 --model_variant；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--model_variant', choices=['PVT-CASCADE','TransCASCADE'], default='TransCASCADE')
    # 设置解析后的运行参数（args）：解析实际命令行参数；运行时显式参数覆盖默认配置。
    parser.add_argument('--output_dir', default=None, help='Optional new direct child of checkpoint directory')
    parser.add_argument('--check_only', action='store_true', help='Validate command, checkpoint metadata and data paths without inference')
    args = parser.parse_args()
    if args.img_size <= 0 or args.vit_patches_size <= 0:
        parser.error('Invalid image or patch size')
    # 检查条件 not args.checkpoint；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not args.checkpoint:
        # 调用 parser.error，执行当前 inference 所需的操作；参数决定处理对象和行为。
        parser.error('--checkpoint is required')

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

    # 设置ViT配置（config_vit）：计算或取得 CONFIGS_ViT_seg[args.vit_name]，供当前 inference 中的后续语句使用。
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    # 设置config_vit.n_classes（config_vit.n_classes）：计算或取得 args.num_classes，供当前 inference 中的后续语句使用。
    config_vit.n_classes = args.num_classes
    # 设置config_vit.n_skip（config_vit.n_skip）：计算或取得 args.n_skip，供当前 inference 中的后续语句使用。
    config_vit.n_skip = args.n_skip

    # 设置args.is_pretrain（args.is_pretrain）：计算或取得 True，供当前 inference 中的后续语句使用。
    args.is_pretrain = True
    # 设置args.exp（args.exp）：计算或取得 'TransCASCADE_' + str(args.img_size)，供当前 inference 中的后续语句使用。
    args.exp = 'TransCASCADE_' + str(args.img_size)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 "{}/{}/{}".format(args.save_path, args.exp, 'TransCASCADE')，供当前 inference 中的后续语句使用。
    snapshot_path = "{}/{}/{}".format(args.save_path, args.exp, 'TransCASCADE')
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    # 更新本次实验权重目录（snapshot_path）：计算或取得 '_' + args.vit_name，供当前 inference 中的后续语句使用。
    snapshot_path += '_' + args.vit_name
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_skip' + str(args.n_skip)，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_skip' + str(args.n_skip)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_epo' +str(args.max_epochs) if args.max_epochs != 30 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_epo' +str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path+'_bs'+str(args.batch_size)，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_lr' + str(args.lr) if args.lr != 0.01 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_lr' + str(args.lr) if args.lr != 0.01 else snapshot_path
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_'+str(args.img_size)，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    # 设置本次实验权重目录（snapshot_path）：计算或取得 snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path，供当前 inference 中的后续语句使用。
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path

    # 设置config_vit.patches.size（config_vit.patches.size）：计算或取得 (args.vit_patches_size, args.vit_patches_size)，供当前 inference 中的后续语句使用。
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    # 检查条件 args.vit_name.find('R50') !=-1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.vit_name.find('R50') !=-1:
        # 设置config_vit.patches.grid（config_vit.patches.grid）：计算或取得 (int(args.img_size/args.vit_patches_size), int(args.img_size/args.vit_patches_size))，供当前 inference 中的后续语句使用。
        config_vit.patches.grid = (int(args.img_size/args.vit_patches_size), int(args.img_size/args.vit_patches_size))

    # 检查条件 args.model_variant == 'PVT-CASCADE'；仅条件成立时进入下方分支，否则继续检查后续分支。
    from lib.experiment_paths import check_checkpoint
    # 设置snapshot（snapshot）：计算或取得 check_checkpoint(args.checkpoint, {'model_variant': args.model_variant, 'img_size': args.img_size, 'num_classes': args.n，供当前 inference 中的后续语句使用。
    from lib.test_preflight import validate_checkpoint_file, validate_volume_files, test_output_dir, create_test_output
    args.checkpoint = str(validate_checkpoint_file(args.checkpoint))
    snapshot = check_checkpoint(args.checkpoint, {'model_variant': args.model_variant, 'img_size': args.img_size, 'num_classes': args.num_classes})
    # 检查条件 args.model_variant == 'TransCASCADE'；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.model_variant == 'TransCASCADE':
        # 调用 check_checkpoint，执行当前 inference 所需的操作；参数决定处理对象和行为。
        check_checkpoint(snapshot, {'vit_name': args.vit_name, 'n_skip': args.n_skip, 'vit_patches_size': args.vit_patches_size})
    # 设置本次实验权重目录（snapshot_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    snapshot_path = os.path.dirname(snapshot)
    # 设置snapshot_name（snapshot_name）：计算或取得 snapshot_path.split('/')[-1]，供当前 inference 中的后续语句使用。
    snapshot_name = snapshot_path.split('/')[-1]

    # 从 datetime 引入 datetime，供本文件的inference逻辑调用。
    # 设置test_save_path（test_save_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    test_save_path = str(test_output_dir(snapshot, 'acdc', args.output_dir))
    args.output_dir = test_save_path

    validate_volume_files(args.list_dir, args.volume_path, 'test')
    if args.check_only:
        print('TEST_PREFLIGHT PASS: command, checkpoint metadata and data paths; model weights not loaded', flush=True)
        sys.exit(0)
    from lib.test_preflight import start_diagnostics
    create_test_output(test_save_path)
    start_diagnostics()
    print('TEST_STAGE model_build_and_cuda', flush=True)
    if args.model_variant == 'PVT-CASCADE':
        net = PVT_CASCADE(n_class=args.num_classes, pretrained=False).cuda()
    else:
        net = TransCASCADE(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()


    # 调用 os.makedirs，执行当前 inference 所需的操作；参数决定处理对象和行为。
    # 从 lib.experiment_paths 引入 record，供本文件的inference逻辑调用。
    from lib.experiment_paths import record
    # 调用 record，执行当前 inference 所需的操作；参数决定处理对象和行为。
    record(test_save_path, args, phase='test', family='acdc', checkpoint=snapshot)
    # 从 lib.file_load_audit 引入 audit_load，供本文件的inference逻辑调用。
    from lib.file_load_audit import audit_load
    # 进入上下文 audit_load('segmentation_checkpoint', snapshot, purpose='test', strict=True)；退出时由上下文管理器负责释放资源或恢复状态。
    print('TEST_STAGE checkpoint_load_start', flush=True)
    with audit_load('segmentation_checkpoint', snapshot, purpose='test', strict=True):
        # 将checkpoint中的参数映射到模型对应层；strict参数决定是否拒绝缺失或多余参数键。
        net.load_state_dict(torch.load(snapshot, map_location='cpu'), strict=True)
    print('TEST_STAGE model_ready_cuda output=' + test_save_path, flush=True)
    # 调用 logging.basicConfig，执行当前 inference 所需的操作；参数决定处理对象和行为。
    logging.basicConfig(filename=os.path.join(test_save_path, "test.log"), level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    # 调用 logging.getLogger，执行当前 inference 所需的操作；参数决定处理对象和行为。
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info(str(args))
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info(snapshot_name)

    
    
    # 设置db_test（db_test）：计算或取得 ACDCdataset(base_dir=args.volume_path,list_dir=args.list_dir, split="test")，供当前 inference 中的后续语句使用。
    db_test =ACDCdataset(base_dir=args.volume_path,list_dir=args.list_dir, split="test")
    # 设置testloader（testloader）：构造数据加载器，按配置批量读取样本；shuffle、worker及batch_size决定读取方式。
    testloader = DataLoader(db_test, batch_size=1, shuffle=False)
    
    # 设置results（results）：计算或取得 inference(args, net, testloader, test_save_path)，供当前 inference 中的后续语句使用。
    results = inference(args, net, testloader, test_save_path)


