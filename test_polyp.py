# 从 lib.project_paths 引入 POLYP_ROOT，供本文件的test_polyp.py逻辑调用。
from lib.project_paths import POLYP_ROOT
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn.functional as F，使后续代码可以访问对应库的接口。
import torch.nn.functional as F
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 os, argparse，使后续代码可以访问对应库的接口。
import os, argparse
# 从 scipy 引入 misc，供本文件的test_polyp.py逻辑调用。
from scipy import misc
# 导入 cv2，使后续代码可以访问对应库的接口。
import cv2

# 从 lib.networks 引入 PVT_CASCADE，供本文件的test_polyp.py逻辑调用。
from lib.networks import PVT_CASCADE
# 从 utils.dataloader 引入 test_dataset，供本文件的test_polyp.py逻辑调用。
from utils.dataloader import test_dataset

# 检查条件 __name__ == '__main__'；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == '__main__':
    # 设置method_name（method_name）：计算或取得 'PolypPVT-CASCADE'，供当前 test_polyp.py 中的后续语句使用。
    method_name = 'PolypPVT-CASCADE'
    # 设置命令行参数解析器（parser）：计算或取得 argparse.ArgumentParser()，供当前 test_polyp.py 中的后续语句使用。
    parser = argparse.ArgumentParser()
    # 注册命令行选项 --testsize；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--testsize', type=int, default=352, help='testing size')
    # 注册命令行选项 --pth_path；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--pth_path', type=str, required=True)
    # 注册命令行选项 --dataset_name；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--dataset_name', default='all')
    # 注册命令行选项 --data_root；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--data_root', default=str(POLYP_ROOT))
    # 注册命令行选项 --output_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--output_dir', default=None, help='Optional new direct child of checkpoint directory')
    # 注册命令行选项 --polyp_protocol；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--polyp_protocol', choices=['internal', 'paper'], default='paper')
    # 注册命令行选项 --paper_root；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--paper_root', default=None)
    # 注册命令行选项 --allow_candidate_checkpoint；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--allow_candidate_checkpoint', action='store_true', help='explicit diagnostic evaluation of a retained Top-N candidate; not the paper best')
    # 设置解析后的运行参数（opt）：解析实际命令行参数；运行时显式参数覆盖默认配置。
    parser.add_argument('--check_only', action='store_true', help='Validate command, checkpoint metadata and data paths without inference')
    from lib.test_config import parse_test_args
    opt = parse_test_args(parser, 'polyp')
    if opt.testsize <= 0:
        parser.error('Invalid image size')
    # 从 lib.experiment_paths 引入 check_checkpoint，供本文件的test_polyp.py逻辑调用。
    from lib.experiment_paths import check_checkpoint
    # 从 pathlib 引入 Path，供本文件的test_polyp.py逻辑调用。
    from pathlib import Path
    # 导入 json，使后续代码可以访问对应库的接口。
    import json
    # 从 lib.polyp_protocol 引入 PAPER_DATASET, PAPER_TEST_COUNTS, canonical_test_name, pair_index，供本文件的test_polyp.py逻辑调用。
    from lib.polyp_protocol import PAPER_DATASET, PAPER_TEST_COUNTS, canonical_test_name, pair_index
    # 从 lib.project_paths 引入 DATA_ROOT，供本文件的test_polyp.py逻辑调用。
    from lib.project_paths import DATA_ROOT
    # 设置expected_dataset（expected_dataset）：计算或取得 PAPER_DATASET if opt.polyp_protocol == 'paper' else opt.dataset_name，供当前 test_polyp.py 中的后续语句使用。
    expected_dataset = PAPER_DATASET if opt.polyp_protocol == 'paper' else opt.dataset_name
    # 设置opt.pth_path（opt.pth_path）：计算或取得 check_checkpoint(opt.pth_path, {'img_size': opt.testsize, 'dataset_name': expected_dataset})，供当前 test_polyp.py 中的后续语句使用。
    from lib.test_preflight import validate_checkpoint_file, test_output_dir, create_test_output, start_diagnostics
    opt.pth_path = str(validate_checkpoint_file(opt.pth_path))
    opt.pth_path = check_checkpoint(opt.pth_path, {'img_size': opt.testsize, 'dataset_name': expected_dataset})
    # 设置模型或运行配置（config）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
    config = json.loads((Path(opt.pth_path).parent / 'config.json').read_text(encoding='utf-8'))
    # 检查条件 config.get('polyp_protocol', 'internal') != opt.polyp_protocol；仅条件成立时进入下方分支，否则继续检查后续分支。
    if config.get('polyp_protocol', 'internal') != opt.polyp_protocol:
        # 显式抛出异常 ValueError('Training and testing polyp protocols differ')，停止当前无效流程，保留报错信息供排查。
        raise ValueError('Training and testing polyp protocols differ')
    # 检查条件 opt.polyp_protocol == 'paper'；仅条件成立时进入下方分支，否则继续检查后续分支。
    if opt.polyp_protocol == 'paper':
        # 设置opt.paper_root（opt.paper_root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        opt.paper_root = str(Path(opt.paper_root or config['paper_root']).expanduser().resolve())
        # 检查条件 Path(opt.paper_root) != Path(config['paper_root']).resolve()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if Path(opt.paper_root) != Path(config['paper_root']).resolve():
            # 显式抛出异常 ValueError('Paper root differs from the training protocol')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Paper root differs from the training protocol')
        # 设置names（names）：计算或取得 list(PAPER_TEST_COUNTS) if opt.dataset_name == 'all' else [canonical_test_name(opt.dataset_name)]，供当前 test_polyp.py 中的后续语句使用。
        names = list(PAPER_TEST_COUNTS) if opt.dataset_name == 'all' else [canonical_test_name(opt.dataset_name)]
        # 检查条件 config.get('checkpoint_policy') != 'author_test_soft_dice'；仅条件成立时进入下方分支，否则继续检查后续分支。
        if config.get('checkpoint_policy') != 'author_test_soft_dice':
            # 显式抛出异常 ValueError('Historical non-author checkpoint policy; retrain using the author protocol')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Historical non-author checkpoint policy; retrain using the author protocol')
        # 检查条件 Path(opt.pth_path).name != 'PolypPVT-CASCADE.pth'；仅条件成立时进入下方分支，否则继续检查后续分支。
        if Path(opt.pth_path).name != 'PolypPVT-CASCADE.pth':
            # 从 utils.polyp_candidate_selection 引入 is_archived_candidate，供本文件的test_polyp.py逻辑调用。
            from utils.polyp_candidate_selection import is_archived_candidate
            # 检查条件 not opt.allow_candidate_checkpoint or not is_archived_candidate(opt.pth_path)；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not opt.allow_candidate_checkpoint or not is_archived_candidate(opt.pth_path):
                # 显式抛出异常 ValueError('Author final test requires PolypPVT-CASCADE.pth; retained Top-N diagnostic needs --allow_candidate_checkpoin，停止当前无效流程，保留报错信息供排查。
                raise ValueError('Author final test requires PolypPVT-CASCADE.pth; retained Top-N diagnostic needs --allow_candidate_checkpoint')
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            print('DIAGNOSTIC_TOPN_CANDIDATE: not the author-selected global best', flush=True)
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置names（names）：计算或取得 [opt.dataset_name]，供当前 test_polyp.py 中的后续语句使用。
        names = [opt.dataset_name]
    
    #torch.cuda.set_device(0)  # set your gpu device
    
    # 设置分割网络（model）：计算或取得 PVT_CASCADE(pretrained=False)，供当前 test_polyp.py 中的后续语句使用。
    opt.output_dir = str(test_output_dir(opt.pth_path, 'polyp', opt.output_dir))
    # Validate every selected dataset before GPU allocation, including the internal protocol.
    for dataset in names:
        root = (Path(opt.paper_root) / 'cascade_polyp_TestDataset' / dataset if opt.polyp_protocol == 'paper'
                else Path(opt.data_root) / dataset / 'test')
        count = len(pair_index(root))
        if opt.polyp_protocol == 'paper' and count != config['paper_counts'][dataset]:
            raise ValueError('Unexpected paper test count: ' + dataset)
        print('TEST_DATA_READY dataset={} pairs={} root={}'.format(dataset, count, root), flush=True)
    if opt.check_only:
        print('TEST_PREFLIGHT PASS: command, checkpoint metadata and data paths; model weights not loaded', flush=True)
        raise SystemExit(0)
    create_test_output(opt.output_dir)
    from lib.experiment_paths import record
    record(opt.output_dir, opt, phase='test', family='polyp', checkpoint=opt.pth_path)
    start_diagnostics()
    print('TEST_STAGE model_build_and_cuda', flush=True)
    model = PVT_CASCADE(pretrained=False)
    model.cuda()
    # 调用 model.cuda，执行当前 test_polyp.py 所需的操作；参数决定处理对象和行为。
    
    # 从 lib.file_load_audit 引入 audit_load，供本文件的test_polyp.py逻辑调用。
    from lib.file_load_audit import audit_load
    # 进入上下文 audit_load('segmentation_checkpoint', opt.pth_path, purpose='test', strict=True)；退出时由上下文管理器负责释放资源或恢复状态。
    print('TEST_STAGE checkpoint_load_start', flush=True)
    with audit_load('segmentation_checkpoint', opt.pth_path, purpose='test', strict=True):
        # 将checkpoint中的参数映射到模型对应层；strict参数决定是否拒绝缺失或多余参数键。
        model.load_state_dict(torch.load(opt.pth_path, map_location='cpu'), strict=True)
    print('TEST_STAGE model_ready_cuda', flush=True)
    # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
    model.eval()
    # 导入 csv，使后续代码可以访问对应库的接口。
    import csv
    # 设置summary（summary）：计算或取得 []，供当前 test_polyp.py 中的后续语句使用。
    from utils.confusion_counts import confusion_counts, sum_counts, format_counts
    summary = []
    # 遍历 names，每次将当前元素绑定给 _data_name，然后执行循环体。
    for _data_name in names:

        ##### put data_path here #####
        # 检查条件 opt.polyp_protocol == 'paper'；仅条件成立时进入下方分支，否则继续检查后续分支。
        if opt.polyp_protocol == 'paper':
            # 设置data_path（data_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            data_path = str(Path(opt.paper_root) / 'cascade_polyp_TestDataset' / _data_name)
            # 检查条件 len(pair_index(data_path)) != config["paper_counts"][_data_name]；仅条件成立时进入下方分支，否则继续检查后续分支。
            if len(pair_index(data_path)) != config["paper_counts"][_data_name]:
                # 显式抛出异常 ValueError('Unexpected paper test count: ' + _data_name)，停止当前无效流程，保留报错信息供排查。
                raise ValueError('Unexpected paper test count: ' + _data_name)
        # 上述条件不成立时执行此备用分支。
        else:
            # 设置data_path（data_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            data_path = os.path.join(opt.data_root, _data_name, 'test')
        
        ##### save_path #####
        # 设置输出保存目录（save_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        save_path = os.path.join(opt.output_dir, _data_name, '')

        # 调用 os.makedirs，执行当前 test_polyp.py 所需的操作；参数决定处理对象和行为。
        os.makedirs(save_path, exist_ok=False)
        # 从 lib.experiment_paths 引入 record，供本文件的test_polyp.py逻辑调用。
        from lib.experiment_paths import record
        # 调用 record，执行当前 test_polyp.py 所需的操作；参数决定处理对象和行为。
        record(save_path, argparse.Namespace(**dict(vars(opt), evaluated_dataset=_data_name, test_path=data_path)),
               # 设置phase（phase）：计算或取得 'test', family='polyp', checkpoint=opt.pth_path)，供当前 test_polyp.py 中的后续语句使用。
               phase='test', family='polyp', checkpoint=opt.pth_path)
        # 同一份权重仅加载一次，五个测试集不得分别选择checkpoint。
        
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('Evaluating ' + data_path)
        
        # 设置image_root（image_root）：计算或取得 '{}/images/'.format(data_path)，供当前 test_polyp.py 中的后续语句使用。
        image_root = '{}/images/'.format(data_path)
        # 设置gt_root（gt_root）：计算或取得 '{}/masks/'.format(data_path)，供当前 test_polyp.py 中的后续语句使用。
        gt_root = '{}/masks/'.format(data_path)
        # 设置测试数据加载器（test_loader）：计算或取得 test_dataset(image_root, gt_root, opt.testsize)，供当前 test_polyp.py 中的后续语句使用。
        test_loader = test_dataset(image_root, gt_root, opt.testsize)
        # 设置num1（num1）：计算或取得 test_loader.size，供当前 test_polyp.py 中的后续语句使用。
        num1 = test_loader.size
        # 设置DSC（DSC）：计算或取得 0.0，供当前 test_polyp.py 中的后续语句使用。
        DSC = 0.0
        # 设置JACARD（JACARD）：计算或取得 0.0，供当前 test_polyp.py 中的后续语句使用。
        JACARD = 0.0
        # 设置rows（rows）：计算或取得 []，供当前 test_polyp.py 中的后续语句使用。
        from research_diagnostics import Report, Confidence, case_matrices, counts_from_matrix, surface_bundle
        research=Report(save_path,_data_name,['background','polyp'])
        rows = []
        # No accumulation of large prediction/GT arrays in memory.
        # 遍历 range(num1)，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(num1):
            if i == 0 or i % 25 == 0:
                print('TEST_PROGRESS dataset={} completed={}/{}'.format(_data_name, i, num1), flush=True)
            # 设置image, gt, name（image, gt, name）：计算或取得 test_loader.load_data()，供当前 test_polyp.py 中的后续语句使用。
            image, gt, name = test_loader.load_data()
            # 设置真实掩膜（gt）：计算或取得 np.asarray(gt, np.float32)，供当前 test_polyp.py 中的后续语句使用。
            gt = np.asarray(gt, np.float32)
            # 更新真实掩膜（gt）：计算或取得 (gt.max() + 1e-8)，供当前 test_polyp.py 中的后续语句使用。
            gt /= (gt.max() + 1e-8)
            # 设置输入图像（image）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
            image = image.cuda()
            
            # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
            with torch.no_grad():
                # 设置res1, res2, res3, res4（res1, res2, res3, res4）：计算或取得 model(image) # forward，供当前 test_polyp.py 中的后续语句使用。
                res1, res2, res3, res4 = model(image) # forward
            
            # eval Dice
            # 设置模型输出或预测结果（res）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
            res = F.upsample(res1 + res2 + res3 + res4, size=gt.shape, mode='bilinear', align_corners=False)

            # 设置模型输出或预测结果（res）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
            res = res.sigmoid().data.cpu().numpy().squeeze()
            # 设置模型输出或预测结果（res）：计算或取得 (res - res.min()) / (res.max() - res.min() + 1e-8)，供当前 test_polyp.py 中的后续语句使用。
            raw_probability=res
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            # 原作者逐图 min-max 保留；存储真正用于指标的二值掩膜而非软概率。        
            
            # 设置input（input）：计算或取得 np.where(res >= 0.5, 1, 0)，供当前 test_polyp.py 中的后续语句使用。
            input = np.where(res >= 0.5, 1, 0)
            # 设置target（target）：计算或取得 np.where(np.array(gt) >= 0.5, 1, 0)，供当前 test_polyp.py 中的后续语句使用。
            target = np.where(np.array(gt) >= 0.5, 1, 0)
            # 检查条件 not cv2.imwrite(save_path+name, (input*255).astype(np.uint8))；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not cv2.imwrite(save_path+name, (input*255).astype(np.uint8)):
                # 显式抛出异常 IOError('Failed to save prediction: ' + name)，停止当前无效流程，保留报错信息供排查。
                raise IOError('Failed to save prediction: ' + name)
            
            # Current sample already persisted; no need to retain full arrays.
            
            # 设置N（N）：计算或取得 gt.shape，供当前 test_polyp.py 中的后续语句使用。
            N = gt.shape
            # 设置smooth（smooth）：计算或取得 1，供当前 test_polyp.py 中的后续语句使用。
            smooth = 1
            # 设置input_flat（input_flat）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            input_flat = np.reshape(input, (-1))
            # 设置target_flat（target_flat）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
            target_flat = np.reshape(target, (-1))
            # 设置intersection（intersection）：计算或取得 (input_flat * target_flat)，供当前 test_polyp.py 中的后续语句使用。
            intersection = (input_flat * target_flat)
            # 设置union（union）：计算或取得 input_flat + target_flat - intersection，供当前 test_polyp.py 中的后续语句使用。
            union = input_flat + target_flat - intersection
            
            # 设置jacard（jacard）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
            jacard = ((np.sum(intersection)+smooth)/(np.sum(union)+smooth))
            # 设置jacard（jacard）：计算或取得 '{:.4f}'.format(jacard)，供当前 test_polyp.py 中的后续语句使用。
            jacard = '{:.4f}'.format(jacard)
            # 设置jacard（jacard）：计算或取得 float(jacard)，供当前 test_polyp.py 中的后续语句使用。
            jacard = float(jacard)
            # 更新JACARD（JACARD）：计算或取得 jacard，供当前 test_polyp.py 中的后续语句使用。
            JACARD += jacard
            
            # 设置Dice指标（dice）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
            dice = (2 * intersection.sum() + smooth) / (input.sum() + target.sum() + smooth)
            # 设置Dice指标（dice）：计算或取得 '{:.4f}'.format(dice)，供当前 test_polyp.py 中的后续语句使用。
            dice = '{:.4f}'.format(dice)
            # 设置Dice指标（dice）：计算或取得 float(dice)，供当前 test_polyp.py 中的后续语句使用。
            dice = float(dice)
            # 更新DSC（DSC）：计算或取得 dice，供当前 test_polyp.py 中的后续语句使用。
            DSC += dice
            # 将本次结果追加到 rows，保留现有列表记录供后续汇总。
            matrices=case_matrices(input,target,2)
            counts=counts_from_matrix(matrices[0],1)
            rows.append((name,dice,jacard,*counts))
            conf=Confidence(2)
            conf.add(input,target,np.where(input==1,raw_probability,1-raw_probability))
            bundle=surface_bundle(input==1,target==1)
            research.add_case(name,input,target,[dict(dice=dice,hd95=None,surface_diagnostics=bundle[2] if bundle else {})],matrices,conf)
            
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('*****************************************************')
        # 进入上下文 open(os.path.join(save_path, 'case_metrics.csv'), 'w', newline='', encoding='utf-8') as stream；退出时由上下文管理器负责释放资源或恢复状态。
        with open(os.path.join(save_path, 'case_metrics.csv'), 'w', newline='', encoding='utf-8') as stream:
            # 设置writer（writer）：计算或取得 csv.writer(stream)，供当前 test_polyp.py 中的后续语句使用。
            writer = csv.writer(stream)
            # 调用 writer.writerow，执行当前 test_polyp.py 所需的操作；参数决定处理对象和行为。
            writer.writerow(['sample', 'dice', 'iou', 'TP', 'TN', 'FP', 'FN'])
            # 调用 writer.writerows，执行当前 test_polyp.py 所需的操作；参数决定处理对象和行为。
            writer.writerows(rows)
        # 将本次结果追加到 summary，保留现有列表记录供后续汇总。
        print('TEST_PROGRESS dataset={} completed={}/{}'.format(_data_name, num1, num1), flush=True)
        for name, dice, iou, *counts in rows:
            print('CASE_TARGET dataset={} sample={} target=polyp dice={:.6f} iou={:.6f} {}'.format(_data_name, name, dice, iou, format_counts(counts)))
        research.finish()
        totals = sum_counts([r[-4:] for r in rows])
        summary.append((_data_name, num1, DSC/num1, JACARD/num1, *totals))
        print('DATASET_TARGET dataset={} target=polyp dice={:.6f} iou={:.6f} {}'.format(_data_name, DSC/num1, JACARD/num1, format_counts(totals)), flush=True)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('Dice Score: ' + str(DSC/num1))
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('Jacard Score: ' + str(JACARD/num1))
        
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print(_data_name, 'Finish!')
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('*****************************************************')

    # 进入上下文 open(os.path.join(opt.output_dir, 'summary.csv'), 'x', newline='', encoding='utf-8') as stream；退出时由上下文管理器负责释放资源或恢复状态。
    with open(os.path.join(opt.output_dir, 'summary.csv'), 'x', newline='', encoding='utf-8') as stream:
        # 设置writer（writer）：计算或取得 csv.writer(stream)，供当前 test_polyp.py 中的后续语句使用。
        writer = csv.writer(stream)
        # 调用 writer.writerow，执行当前 test_polyp.py 所需的操作；参数决定处理对象和行为。
        writer.writerow(['dataset', 'count', 'mean_dice', 'mean_iou', 'TP', 'TN', 'FP', 'FN'])
        # 调用 writer.writerows，执行当前 test_polyp.py 所需的操作；参数决定处理对象和行为。
        writer.writerows(summary)
