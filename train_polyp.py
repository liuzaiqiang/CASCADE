# 从 lib.project_paths 引入 POLYP_ROOT, MODEL_OUTPUT_ROOT，供本文件的train_polyp.py逻辑调用。
from lib.project_paths import POLYP_ROOT, MODEL_OUTPUT_ROOT
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 argparse，使后续代码可以访问对应库的接口。
import argparse
# 从 datetime 引入 datetime，供本文件的train_polyp.py逻辑调用。
from datetime import datetime
# 导入 logging，使后续代码可以访问对应库的接口。
import logging

# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn.functional as F，使后续代码可以访问对应库的接口。
import torch.nn.functional as F
# 从 torch.autograd 引入 Variable，供本文件的train_polyp.py逻辑调用。
from torch.autograd import Variable
# 从 torch.nn.modules.loss 引入 CrossEntropyLoss，供本文件的train_polyp.py逻辑调用。
from torch.nn.modules.loss import CrossEntropyLoss

# 导入 matplotlib.pyplot as plt，使后续代码可以访问对应库的接口。
import matplotlib.pyplot as plt

# 从 lib.networks 引入 PVT_CASCADE，供本文件的train_polyp.py逻辑调用。
from lib.networks import PVT_CASCADE
# 从 utils.dataloader 引入 get_loader, test_dataset，供本文件的train_polyp.py逻辑调用。
from utils.dataloader import get_loader, test_dataset
# 从 utils.utils 引入 clip_gradient, adjust_lr, AvgMeter，供本文件的train_polyp.py逻辑调用。
from utils.utils import clip_gradient, adjust_lr, AvgMeter
# 从 utils.polyp_candidate_selection 引入 PolypTopN, validate_polyp_topk, atomic_checkpoint，供本文件的train_polyp.py逻辑调用。
from utils.polyp_candidate_selection import PolypTopN, validate_polyp_topk, atomic_checkpoint

        
# 定义 structure_loss 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def structure_loss(pred, mask):
    # 设置weit（weit）：计算或取得 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)，供当前 structure_loss 中的后续语句使用。
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    # 设置wbce（wbce）：计算或取得 F.binary_cross_entropy_with_logits(pred, mask, reduce='none')，供当前 structure_loss 中的后续语句使用。
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    # 设置wbce（wbce）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    # 设置pred（pred）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
    pred = torch.sigmoid(pred)
    # 设置inter（inter）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    # 设置union（union）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    # 设置wiou（wiou）：计算或取得 1 - (inter + 1) / (union - inter + 1)，供当前 structure_loss 中的后续语句使用。
    wiou = 1 - (inter + 1) / (union - inter + 1)

    # 结束当前函数并将 (wbce + wiou).mean() 返回调用者，作为后续计算或判断的输入。
    return (wbce + wiou).mean()


# 评估或权重更新辅助操作不构建梯度图，减少显存占用并避免无意反向传播。
@torch.no_grad()
# 定义 test 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def test(model, path, dataset):

    # 设置data_path（data_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    data_path = os.path.join(path, dataset) if opt.polyp_protocol == 'paper' else path
    # 设置image_root（image_root）：计算或取得 '{}/images/'.format(data_path)，供当前 test 中的后续语句使用。
    image_root = '{}/images/'.format(data_path)
    # 设置gt_root（gt_root）：计算或取得 '{}/masks/'.format(data_path)，供当前 test 中的后续语句使用。
    gt_root = '{}/masks/'.format(data_path)
    # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
    model.eval()
    # 设置测试数据加载器（test_loader）：计算或取得 test_dataset(image_root, gt_root, opt.img_size)，供当前 test 中的后续语句使用。
    test_loader = test_dataset(image_root, gt_root, opt.img_size)
    # 设置num1（num1）：计算或取得 test_loader.size，供当前 test 中的后续语句使用。
    num1 = test_loader.size
    # 设置DSC（DSC）：计算或取得 0.0，供当前 test 中的后续语句使用。
    DSC = 0.0
    # 遍历 range(num1)，每次将当前元素绑定给 i，然后执行循环体。
    for i in range(num1):
        # 设置image, gt, name（image, gt, name）：计算或取得 test_loader.load_data()，供当前 test 中的后续语句使用。
        image, gt, name = test_loader.load_data()
        # 设置真实掩膜（gt）：计算或取得 np.asarray(gt, np.float32)，供当前 test 中的后续语句使用。
        gt = np.asarray(gt, np.float32)
        # 更新真实掩膜（gt）：计算或取得 (gt.max() + 1e-8)，供当前 test 中的后续语句使用。
        gt /= (gt.max() + 1e-8)
        # 设置输入图像（image）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
        image = image.cuda()

        # 设置res1, res2, res3, res4（res1, res2, res3, res4）：计算或取得 model(image) # forward，供当前 test 中的后续语句使用。
        res1, res2, res3, res4 = model(image) # forward
        
        
        # 设置模型输出或预测结果（res）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
        res = F.upsample(res1 + res2 + res3 + res4, size=gt.shape, mode='bilinear', align_corners=False) # additive aggregation and upsampling
        # 设置模型输出或预测结果（res）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
        res = res.sigmoid().data.cpu().numpy().squeeze() # apply sigmoid aggregation for binary segmentation
        # 设置模型输出或预测结果（res）：计算或取得 (res - res.min()) / (res.max() - res.min() + 1e-8)，供当前 test 中的后续语句使用。
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        
        # eval Dice
        # 设置input（input）：计算或取得 res，供当前 test 中的后续语句使用。
        input = res
        # 设置target（target）：计算或取得 np.array(gt)，供当前 test 中的后续语句使用。
        target = np.array(gt)
        # 设置N（N）：计算或取得 gt.shape，供当前 test 中的后续语句使用。
        N = gt.shape
        # 设置smooth（smooth）：计算或取得 1，供当前 test 中的后续语句使用。
        smooth = 1
        # 设置input_flat（input_flat）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
        input_flat = np.reshape(input, (-1))
        # 设置target_flat（target_flat）：按给定形状重塑张量，保持元素总数；注意view对存储连续性的要求。
        target_flat = np.reshape(target, (-1))
        # 设置intersection（intersection）：计算或取得 (input_flat * target_flat)，供当前 test 中的后续语句使用。
        intersection = (input_flat * target_flat)
        # 设置Dice指标（dice）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
        dice = (2 * intersection.sum() + smooth) / (input.sum() + target.sum() + smooth)
        # 设置Dice指标（dice）：计算或取得 '{:.4f}'.format(dice)，供当前 test 中的后续语句使用。
        dice = '{:.4f}'.format(dice)
        # 设置Dice指标（dice）：计算或取得 float(dice)，供当前 test 中的后续语句使用。
        dice = float(dice)
        # 设置DSC（DSC）：计算或取得 DSC + dice，供当前 test 中的后续语句使用。
        DSC = DSC + dice

    # 结束当前函数并将 DSC / num1, num1 返回调用者，作为后续计算或判断的输入。
    return DSC / num1, num1

# 定义 train 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def train(train_loader, model, optimizer, epoch, test_path, model_name = 'PVT-CASCADE'):
    # 切换到训练模式，使BatchNorm与Dropout按训练行为工作；不等同于启用梯度计算。
    model.train()
    # 声明 best 使用模块级状态，使函数内赋值能够更新同一变量。
    global best
    # 设置size_rates（size_rates）：计算或取得 [0.75, 1, 1.25]，供当前 train 中的后续语句使用。
    size_rates = [0.75, 1, 1.25] 
    # 设置loss_record（loss_record）：计算或取得 AvgMeter()，供当前 train 中的后续语句使用。
    loss_record = AvgMeter()
    # 设置epoch_loss_sum（epoch_loss_sum）：计算或取得 0.0，供当前 train 中的后续语句使用。
    epoch_loss_sum = 0.0
    # 设置epoch_samples（epoch_samples）：计算或取得 0，供当前 train 中的后续语句使用。
    epoch_samples = 0
    # 遍历 enumerate(train_loader, start=1)，每次将当前元素绑定给 i, pack，然后执行循环体。
    for i, pack in enumerate(train_loader, start=1):
        # 遍历 size_rates，每次将当前元素绑定给 rate，然后执行循环体。
        for rate in size_rates:
            # 清除上一优化步骤残留的参数梯度，防止非预期的梯度累积。
            optimizer.zero_grad()
            # ---- data prepare ----
            # 设置images, gts（images, gts）：计算或取得 pack，供当前 train 中的后续语句使用。
            images, gts = pack
            # 设置输入图像批次（images）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
            images = Variable(images).cuda()
            # 设置gts（gts）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
            gts = Variable(gts).cuda()
            # ---- rescale ----
            # 设置trainsize（trainsize）：计算或取得 int(round(opt.img_size * rate / 32) * 32)，供当前 train 中的后续语句使用。
            trainsize = int(round(opt.img_size * rate / 32) * 32)
            # 检查条件 rate != 1；仅条件成立时进入下方分支，否则继续检查后续分支。
            if rate != 1:
                # 设置输入图像批次（images）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
                images = F.upsample(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                # 设置gts（gts）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
                gts = F.upsample(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
            
            # ---- forward ----
            # 设置P1, P2, P3, P4（P1, P2, P3, P4）：计算或取得 model(images)，供当前 train 中的后续语句使用。
            P1, P2, P3, P4= model(images)
            
            # ---- loss function ----
            # 设置loss_P1（loss_P1）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            loss_P1 = structure_loss(P1, gts)
            # 设置loss_P2（loss_P2）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            loss_P2 = structure_loss(P2, gts)
            # 设置loss_P3（loss_P3）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            loss_P3 = structure_loss(P3, gts)
            # 设置loss_P4（loss_P4）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            loss_P4 = structure_loss(P4, gts)
            
            # 设置alpha, beta, gamma, zeta（alpha, beta, gamma, zeta）：计算或取得 1., 1., 1., 1.，供当前 train 中的后续语句使用。
            alpha, beta, gamma, zeta = 1., 1., 1., 1. 

            # 设置参与反向传播的损失（loss）：计算或取得 alpha * loss_P1 + beta * loss_P2 + gamma * loss_P3 + zeta * loss_P4 # current setting is for additive aggregation.，供当前 train 中的后续语句使用。
            loss = alpha * loss_P1 + beta * loss_P2 + gamma * loss_P3 + zeta * loss_P4 # current setting is for additive aggregation.
            
            # ---- backward ----
            # 根据当前损失反向传播，计算可训练参数的梯度；此行本身不更新参数。
            loss.backward()
            # 调用 clip_gradient，执行当前 train 所需的操作；参数决定处理对象和行为。
            clip_gradient(optimizer, opt.clip)
            # 利用当前反向传播所得梯度执行一次优化器更新，修改模型参数。
            optimizer.step()
            # 更新epoch_loss_sum（epoch_loss_sum）：计算或取得 loss.item() * images.shape[0]，供当前 train 中的后续语句使用。
            epoch_loss_sum += loss.item() * images.shape[0]
            # 更新epoch_samples（epoch_samples）：计算或取得 images.shape[0]，供当前 train 中的后续语句使用。
            epoch_samples += images.shape[0]
            # ---- recording loss ----
            # 检查条件 rate == 1；仅条件成立时进入下方分支，否则继续检查后续分支。
            if rate == 1:
                # 调用 loss_record.update，执行当前 train 所需的操作；参数决定处理对象和行为。
                loss_record.update(loss.data, opt.batchsize)
                
        # ---- train visualization ----
        # 检查条件 i % 20 == 0 or i == total_step；仅条件成立时进入下方分支，否则继续检查后续分支。
        if i % 20 == 0 or i == total_step:
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                  ' loss: {:0.4f}]'.
                  # 调用 format，执行当前 train 所需的操作；参数决定处理对象和行为。
                  format(datetime.now(), epoch, opt.epoch, i, total_step,
                         # 调用 loss_record.show，执行当前 train 所需的操作；参数决定处理对象和行为。
                         loss_record.show()))
    # save model 
    # 设置输出保存目录（save_path）：计算或取得 (opt.train_save)，供当前 train 中的后续语句使用。
    save_path = (opt.train_save)
    # 检查条件 not os.path.exists(save_path)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not os.path.exists(save_path):
        # 调用 os.makedirs，执行当前 train 所需的操作；参数决定处理对象和行为。
        os.makedirs(save_path)
    # 检查条件 not epoch_samples；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not epoch_samples:
        # 显式抛出异常 RuntimeError('No training samples processed')，停止当前无效流程，保留报错信息供排查。
        raise RuntimeError('No training samples processed')
    # 设置本轮平均训练损失（epoch_loss）：计算或取得 epoch_loss_sum / epoch_samples，供当前 train 中的后续语句使用。
    epoch_loss = epoch_loss_sum / epoch_samples
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info('EPOCH_TRAIN epoch=%d mean_multiscale_loss=%.8f sample_updates=%d', epoch, epoch_loss, epoch_samples)
    # 检查条件 opt.save_last and epoch == opt.epoch；仅条件成立时进入下方分支，否则继续检查后续分支。
    if opt.save_last and epoch == opt.epoch:
        # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
        torch.save(model.state_dict(), os.path.join(save_path, 'last.pth'))
    # 严格复现作者：paper用五个测试集的逐图Soft Dice选best；不是独立盲测。
    # internal为显式非论文对照协议，仅使用独立val。

    # 声明 dict_plot 使用模块级状态，使函数内赋值能够更新同一变量。
    global dict_plot
   
    # 检查条件 (epoch + 1) % 1 == 0；仅条件成立时进入下方分支，否则继续检查后续分支。
    if (epoch + 1) % 1 == 0:
        # 设置total_dice（total_dice）：计算或取得 0，供当前 train 中的后续语句使用。
        total_dice = 0
        # 设置total_images（total_images）：计算或取得 0，供当前 train 中的后续语句使用。
        total_images = 0
        # 设置dataset_metrics（dataset_metrics）：初始化容器，随后按需要填充数据或记录。
        dataset_metrics = {}
        # 设置datasets（datasets）：计算或取得 ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB'] if opt.polyp_protocol == 'paper' else ['valida，供当前 train 中的后续语句使用。
        datasets = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB'] if opt.polyp_protocol == 'paper' else ['validation']
        # 遍历 datasets，每次将当前元素绑定给 dataset，然后执行循环体。
        for dataset in datasets:
            # 设置dataset_dice, n_images（dataset_dice, n_images）：计算或取得 test(model, test_path, dataset)，供当前 train 中的后续语句使用。
            dataset_dice, n_images = test(model, test_path, dataset)
            # 更新total_dice（total_dice）：计算或取得 (n_images*dataset_dice)，供当前 train 中的后续语句使用。
            total_dice += (n_images*dataset_dice)
            # 更新total_images（total_images）：计算或取得 n_images，供当前 train 中的后续语句使用。
            total_images += n_images
            # 设置dataset_metrics[dataset]（dataset_metrics[dataset]）：初始化容器，随后按需要填充数据或记录。
            dataset_metrics[dataset] = {'soft_dice': float(dataset_dice), 'count': int(n_images)}
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info('epoch: {}, dataset: {}, dice: {}'.format(epoch, dataset, dataset_dice))
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            print(dataset, ': ', dataset_dice)
            # 将本次结果追加到 dict_plot[dataset]，保留现有列表记录供后续汇总。
            dict_plot[dataset].append(dataset_dice)
        # 设置样本数加权的平均Soft Dice（meandice）：计算或取得 total_dice/total_images，供当前 train 中的后续语句使用。
        meandice = total_dice/total_images
        # 检查条件 not np.isfinite(meandice) or not 0 <= meandice <= 1；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not np.isfinite(meandice) or not 0 <= meandice <= 1:
            # 显式抛出异常 ValueError('Invalid Polyp selection Dice: {}'.format(meandice))，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Invalid Polyp selection Dice: {}'.format(meandice))
        # 将本次结果追加到 dict_plot['test']，保留现有列表记录供后续汇总。
        dict_plot['test'].append(meandice)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('Selection mean soft Dice ({}): {}'.format(opt.selection_split, meandice))
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info('Selection mean soft Dice (%s): %s', opt.selection_split, meandice)
        # 检查条件 meandice > best；仅条件成立时进入下方分支，否则继续检查后续分支。
        if meandice > best:
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info('New best Dice epoch=%d val_dice=%.8f train_loss=%.8f', epoch, meandice, epoch_loss)
            # 设置历史最高筛选指标（best）：计算或取得 max(best, meandice)，供当前 train 中的后续语句使用。
            best = max(best, meandice)
            # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
            atomic_checkpoint(lambda path: torch.save(model.state_dict(), path), os.path.join(save_path, model_name + '.pth'))
            # Top-N开启时不再额外保存历史best副本，避免绕过榜单容量。
            # 检查条件 polyp_topn is None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if polyp_topn is None:
                # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
                torch.save(model.state_dict(), save_path +str(epoch)+ '' + model_name + '-best.pth')
        # Top-N仅额外记录训练轨迹；不影响原作者全局best及最终测试，不重复推理。
        # 检查条件 polyp_topn is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
        if polyp_topn is not None:
            # 设置event（event）：计算或取得 polyp_topn.observe(epoch, meandice, epoch_loss, dataset_metrics,，供当前 train 中的后续语句使用。
            event = polyp_topn.observe(epoch, meandice, epoch_loss, dataset_metrics,
                                       # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
                                       lambda path: torch.save(model.state_dict(), path))
            # 检查条件 event is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if event is not None:
                # 设置message（message）：计算或取得 'POLYP_TOPN_ENTER epoch={} dice={:.8f} rank={} checkpoint={} evicted_deleted={}'.format(，供当前 train 中的后续语句使用。
                message = 'POLYP_TOPN_ENTER epoch={} dice={:.8f} rank={} checkpoint={} evicted_deleted={}'.format(
                    epoch, meandice, event['rank_on_entry'], event['checkpoint'], event['evicted_checkpoints'])
                # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
                print(message, flush=True)
                # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
                logging.info(message)
    
# 检查条件 __name__ == '__main__'；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == '__main__':
    # 设置dict_plot（dict_plot）：初始化容器，随后按需要填充数据或记录。
    dict_plot = {name: [] for name in ['validation', 'test', 'CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']}
    # 设置name（name）：计算或取得 ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'test']，供当前 train 中的后续语句使用。
    name = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'test']
    ##################model_name#############################
    # 设置model_name（model_name）：计算或取得 'PolypPVT-CASCADE'，供当前 train 中的后续语句使用。
    model_name = 'PolypPVT-CASCADE'
    ###############################################
    # 设置命令行参数解析器（parser）：计算或取得 argparse.ArgumentParser()，供当前 train 中的后续语句使用。
    parser = argparse.ArgumentParser()

    # 注册命令行选项 --epoch；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--epoch', type=int,
                        # 设置default（default）：计算或取得 100, help='epoch number')，供当前 train 中的后续语句使用。
                        default=100, help='epoch number')

    # 注册命令行选项 --lr；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--lr', type=float,
                        # 设置default（default）：计算或取得 1e-4, help='learning rate')，供当前 train 中的后续语句使用。
                        default=1e-4, help='learning rate')

    # 注册命令行选项 --optimizer；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--optimizer', type=str,
                        # 设置default（default）：计算或取得 'AdamW', help='choosing optimizer AdamW or SGD')，供当前 train 中的后续语句使用。
                        default='AdamW', help='choosing optimizer AdamW or SGD')

    # 注册命令行选项 --augmentation；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--augmentation',
                        # 设置default（default）：计算或取得 False, help='choose to do random flip rotation')，供当前 train 中的后续语句使用。
                        default=False, help='choose to do random flip rotation')

    # 注册命令行选项 --batchsize；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--batchsize', type=int,
                        # 设置default（default）：计算或取得 16, help='training batch size')，供当前 train 中的后续语句使用。
                        default=16, help='training batch size')

    # 注册命令行选项 --img_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--img_size', type=int,
                        # 设置default（default）：计算或取得 352, help='training dataset size')，供当前 train 中的后续语句使用。
                        default=352, help='training dataset size')

    # 注册命令行选项 --clip；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--clip', type=float,
                        # 设置default（default）：计算或取得 0.5, help='gradient clipping margin')，供当前 train 中的后续语句使用。
                        default=0.5, help='gradient clipping margin')

    # 注册命令行选项 --decay_rate；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--decay_rate', type=float,
                        # 设置default（default）：计算或取得 0.1, help='decay rate of learning rate')，供当前 train 中的后续语句使用。
                        default=0.1, help='decay rate of learning rate')

    # 注册命令行选项 --decay_epoch；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--decay_epoch', type=int,
                        # 设置default（default）：计算或取得 200, help='every n epochs decay learning rate')，供当前 train 中的后续语句使用。
                        default=200, help='every n epochs decay learning rate')

    # 注册命令行选项 --train_path；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--train_path', type=str,
                        # 设置default（default）：计算或取得 None,，供当前 train 中的后续语句使用。
                        default=None,
                        # 设置help（help）：计算或取得 'path to train dataset')，供当前 train 中的后续语句使用。
                        help='path to train dataset')

    # 注册命令行选项 --val_path；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--val_path', type=str,
                        # 设置default（default）：计算或取得 None,，供当前 train 中的后续语句使用。
                        default=None,
                        # 设置help（help）：计算或取得 'independent validation split; never pass a test split')，供当前 train 中的后续语句使用。
                        help='independent validation split; never pass a test split')

    # 注册命令行选项 --train_save；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--train_save', type=str,
                        # 设置default（default）：计算或取得 str(MODEL_OUTPUT_ROOT))，供当前 train 中的后续语句使用。
                        default=str(MODEL_OUTPUT_ROOT))

    # 注册命令行选项 --dataset_name；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--dataset_name', default='ColonDB')
    # 注册命令行选项 --seed；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--seed', type=int, default=2222)
    # 注册命令行选项 --num_workers；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--num_workers', type=int, default=4)
    # 注册命令行选项 --pretrained_weight；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--pretrained_weight', default=None)
    # 注册命令行选项 --save_last；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--save_last', type=int, choices=[0, 1], default=1)
    # 注册命令行选项 --polyp_protocol；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--polyp_protocol', choices=['internal', 'paper'], default='paper')
    # 注册命令行选项 --paper_root；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--paper_root', default=None, help='Author polyp root containing cascade_polyp_TrainDataset and cascade_polyp_TestDataset')
    # 注册命令行选项 --polyp_topk_enabled；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--polyp_topk_enabled', type=int, choices=[0, 1], default=1)
    # 注册命令行选项 --polyp_topk_size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--polyp_topk_size', type=int, default=6)
    # 注册命令行选项 --polyp_topk_dice_threshold；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--polyp_topk_dice_threshold', type=float, default=0.0, help='minimum selection Dice in percent [0,100]')
    # 设置解析后的运行参数（opt）：解析实际命令行参数；运行时显式参数覆盖默认配置。
    opt = parser.parse_args()
    # 调用 validate_polyp_topk，执行当前 train 所需的操作；参数决定处理对象和行为。
    validate_polyp_topk(opt.polyp_topk_enabled, opt.polyp_topk_size, opt.polyp_topk_dice_threshold)
    # 从 pathlib 引入 Path，供本文件的train逻辑调用。
    from pathlib import Path
    # 从 lib.project_paths 引入 DATA_ROOT，供本文件的train逻辑调用。
    from lib.project_paths import DATA_ROOT
    # 从 lib.polyp_protocol 引入 PAPER_DATASET, inspect_paper_protocol，供本文件的train逻辑调用。
    from lib.polyp_protocol import PAPER_DATASET, inspect_paper_protocol
    # 从 lib.polyp_splits 引入 check_polyp_splits，供本文件的train逻辑调用。
    from lib.polyp_splits import check_polyp_splits
    # 检查条件 opt.polyp_protocol == 'paper'；仅条件成立时进入下方分支，否则继续检查后续分支。
    if opt.polyp_protocol == 'paper':
        # 设置opt.dataset_name（opt.dataset_name）：计算或取得 PAPER_DATASET，供当前 train 中的后续语句使用。
        opt.dataset_name = PAPER_DATASET
        # 设置opt.paper_root（opt.paper_root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        opt.paper_root = str(Path(opt.paper_root or DATA_ROOT / 'polyp').expanduser().resolve())
        # 设置opt.train_path（opt.train_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        opt.train_path = str(Path(opt.train_path or Path(opt.paper_root) / 'cascade_polyp_TrainDataset').expanduser().resolve())
        # 检查条件 opt.val_path；仅条件成立时进入下方分支，否则继续检查后续分支。
        if opt.val_path:
            # 显式抛出异常 ValueError('Paper protocol uses the full official training pool and five cascade_polyp_TestDataset benchmarks for best s，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Paper protocol uses the full official training pool and five cascade_polyp_TestDataset benchmarks for best selection; use explicit internal mode for independent validation')
        # 设置opt.test_path（opt.test_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        opt.test_path = str(Path(opt.paper_root) / 'cascade_polyp_TestDataset')
        # 设置opt.paper_counts（opt.paper_counts）：计算或取得 inspect_paper_protocol(opt.train_path, opt.test_path)，供当前 train 中的后续语句使用。
        opt.paper_counts = inspect_paper_protocol(opt.train_path, opt.test_path)
        # 设置opt.checkpoint_policy（opt.checkpoint_policy）：计算或取得 'author_test_soft_dice'，供当前 train 中的后续语句使用。
        opt.checkpoint_policy = 'author_test_soft_dice'
        # 设置opt.selection_split（opt.selection_split）：计算或取得 'cascade_polyp_TestDataset'，供当前 train 中的后续语句使用。
        opt.selection_split = 'cascade_polyp_TestDataset'
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('PAPER_PROTOCOL:', opt.paper_counts, 'CHECKPOINT_POLICY:', opt.checkpoint_policy, flush=True)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('WARNING: Author protocol reuses test labels for checkpoint selection; results are not independent blind-test estimates.', flush=True)
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置opt.train_path（opt.train_path）：计算或取得 opt.train_path or str(POLYP_ROOT / opt.dataset_name / 'train')，供当前 train 中的后续语句使用。
        opt.train_path = opt.train_path or str(POLYP_ROOT / opt.dataset_name / 'train')
        # 设置opt.val_path（opt.val_path）：计算或取得 opt.val_path or str(POLYP_ROOT / opt.dataset_name / 'val')，供当前 train 中的后续语句使用。
        opt.val_path = opt.val_path or str(POLYP_ROOT / opt.dataset_name / 'val')
        # 检查条件 Path(opt.val_path).resolve().name.lower() not in ('val', 'valid', 'validation')；仅条件成立时进入下方分支，否则继续检查后续分支。
        if Path(opt.val_path).resolve().name.lower() not in ('val', 'valid', 'validation'):
            # 显式抛出异常 ValueError('Require an independent validation directory')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Require an independent validation directory')
        # 调用 check_polyp_splits，执行当前 train 所需的操作；参数决定处理对象和行为。
        check_polyp_splits(opt.train_path, opt.val_path)
        # 设置opt.checkpoint_policy（opt.checkpoint_policy）：计算或取得 'validation_dice'，供当前 train 中的后续语句使用。
        opt.checkpoint_policy = 'validation_dice'
        # 设置opt.selection_split（opt.selection_split）：计算或取得 'val'，供当前 train 中的后续语句使用。
        opt.selection_split = 'val'
        # 设置opt.test_path（opt.test_path）：计算或取得 opt.val_path，供当前 train 中的后续语句使用。
        opt.test_path = opt.val_path
    # 导入 random，使后续代码可以访问对应库的接口。
    import random
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    random.seed(opt.seed)
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    np.random.seed(opt.seed)
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    torch.manual_seed(opt.seed)
    # 调用 torch.cuda.manual_seed_all，执行当前 train 所需的操作；参数决定处理对象和行为。
    torch.cuda.manual_seed_all(opt.seed)
    # 从 lib.experiment_paths 引入 reserve, record，供本文件的train逻辑调用。
    from lib.experiment_paths import reserve, record
    # 设置opt.train_save（opt.train_save）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    opt.train_save = os.path.join(reserve('Polyp', opt.dataset_name, 'PVT-CASCADE', opt.img_size, opt.batchsize, opt.epoch, opt.lr, opt.seed, opt.train_save, encoder='pvt_v2_b2', optimizer=opt.optimizer), '')
    # 从 lib.project_paths 引入 PVT_WEIGHT，供本文件的train逻辑调用。
    from lib.project_paths import PVT_WEIGHT
    # 调用 record，执行当前 train 所需的操作；参数决定处理对象和行为。
    record(opt.train_save, opt, family='polyp', pretrained=opt.pretrained_weight or PVT_WEIGHT)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print('RUN_OUTPUT:', opt.train_save, flush=True)
    # 调用 logging.basicConfig，执行当前 train 所需的操作；参数决定处理对象和行为。
    logging.basicConfig(filename=os.path.join(opt.train_save, 'train_log_'+model_name+'.log'),
                        # 设置format（format）：计算或取得 '[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',，供当前 train 中的后续语句使用。
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        # 设置level（level）：计算或取得 logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')，供当前 train 中的后续语句使用。
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')

    # ---- build models ----
    #torch.cuda.set_device(2)  # set your gpu device
    # 设置分割网络（model）：计算或取得 PVT_CASCADE(pretrained_path=opt.pretrained_weight)，供当前 train 中的后续语句使用。
    model = PVT_CASCADE(pretrained_path=opt.pretrained_weight)
    # 调用 model.cuda，执行当前 train 所需的操作；参数决定处理对象和行为。
    model.cuda()
    
    # 设置历史最高筛选指标（best）：计算或取得 0.0 if opt.polyp_protocol == 'paper' else -1.0，供当前 train 中的后续语句使用。
    best = 0.0 if opt.polyp_protocol == 'paper' else -1.0
    # 设置polyp_topn（polyp_topn）：计算或取得 (PolypTopN(opt.train_save, opt.polyp_topk_size, opt.polyp_topk_dice_threshold, opt.selection_split)，供当前 train 中的后续语句使用。
    polyp_topn = (PolypTopN(opt.train_save, opt.polyp_topk_size, opt.polyp_topk_dice_threshold, opt.selection_split)
                  if opt.polyp_topk_enabled else None)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print('POLYP_TOPN enabled={} N={} threshold_percent={} retain_evicted=False'.format(
          opt.polyp_topk_enabled, opt.polyp_topk_size, opt.polyp_topk_dice_threshold), flush=True)

    # 设置params（params）：计算或取得 model.parameters()，供当前 train 中的后续语句使用。
    params = model.parameters()

    # 检查条件 opt.optimizer == 'AdamW'；仅条件成立时进入下方分支，否则继续检查后续分支。
    if opt.optimizer == 'AdamW':
        # 设置优化器（optimizer）：计算或取得 torch.optim.AdamW(params, opt.lr, weight_decay=1e-4)，供当前 train 中的后续语句使用。
        optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=1e-4)
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置优化器（optimizer）：计算或取得 torch.optim.SGD(params, opt.lr, weight_decay=1e-4, momentum=0.9)，供当前 train 中的后续语句使用。
        optimizer = torch.optim.SGD(params, opt.lr, weight_decay=1e-4, momentum=0.9)

    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print(optimizer)
    # 设置image_root（image_root）：计算或取得 '{}/images/'.format(opt.train_path)，供当前 train 中的后续语句使用。
    image_root = '{}/images/'.format(opt.train_path)
    # 设置gt_root（gt_root）：计算或取得 '{}/masks/'.format(opt.train_path)，供当前 train 中的后续语句使用。
    gt_root = '{}/masks/'.format(opt.train_path)

    # 设置训练数据加载器（train_loader）：计算或取得 get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.img_size,，供当前 train 中的后续语句使用。
    train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.img_size,
                              # 设置augmentation（augmentation）：计算或取得 opt.augmentation, num_workers=opt.num_workers)，供当前 train 中的后续语句使用。
                              augmentation=opt.augmentation, num_workers=opt.num_workers)
    # 设置total_step（total_step）：计算或取得 len(train_loader)，供当前 train 中的后续语句使用。
    total_step = len(train_loader)
    # 从 lib.experiment_paths 引入 record_model_runtime，供本文件的train逻辑调用。
    from lib.experiment_paths import record_model_runtime
    # 调用 record_model_runtime，执行当前 train 所需的操作；参数决定处理对象和行为。
    record_model_runtime(opt.train_save, model, optimizer=optimizer, loaders={'train': train_loader},
                         # 设置details（details）：初始化容器，随后按需要填充数据或记录。
                         details={'selection_split': opt.selection_split, 'checkpoint_policy': opt.checkpoint_policy, 'training_scales': [0.75, 1.0, 1.25],
                                  'model_variant': 'PVT-CASCADE'})

    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("#" * 20, "Start Training", "#" * 20)

    # 遍历 range(1, opt.epoch + 1)，每次将当前元素绑定给 epoch，然后执行循环体。
    for epoch in range(1, opt.epoch + 1):
        # 调用 adjust_lr，执行当前 train 所需的操作；参数决定处理对象和行为。
        adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        # 调用 train，执行当前 train 所需的操作；参数决定处理对象和行为。
        train(train_loader, model, optimizer, epoch, opt.test_path, model_name = model_name)
    
