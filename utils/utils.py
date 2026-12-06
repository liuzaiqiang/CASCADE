
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn as nn，使后续代码可以访问对应库的接口。
import torch.nn as nn
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 从 medpy 引入 metric，供本文件的utils.py逻辑调用。
from medpy import metric
# 从 scipy.ndimage 引入 zoom，供本文件的utils.py逻辑调用。
from scipy.ndimage import zoom
# 导入 seaborn as sns，使后续代码可以访问对应库的接口。
import seaborn as sns

# 导入 SimpleITK as sitk，使后续代码可以访问对应库的接口。
import SimpleITK as sitk
# 导入 pandas as pd，使后续代码可以访问对应库的接口。
import pandas as pd


# 从 thop 引入 profile，供本文件的utils.py逻辑调用。
from thop import profile
# 从 thop 引入 clever_format，供本文件的utils.py逻辑调用。
from thop import clever_format


# 定义 clip_gradient 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def clip_gradient(optimizer, grad_clip):
    """
    For calibrating misalignment gradient via cliping gradient technique
    :param optimizer:
    :param grad_clip:
    :return:
    """
    # 遍历 optimizer.param_groups，每次将当前元素绑定给 group，然后执行循环体。
    for group in optimizer.param_groups:
        # 遍历 group['params']，每次将当前元素绑定给 param，然后执行循环体。
        for param in group['params']:
            # 检查条件 param.grad is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if param.grad is not None:
                # 调用 param.grad.data.clamp_，执行当前 clip_gradient 所需的操作；参数决定处理对象和行为。
                param.grad.data.clamp_(-grad_clip, grad_clip)


# 定义 adjust_lr 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    # 设置decay（decay）：计算或取得 decay_rate ** (epoch // decay_epoch)，供当前 adjust_lr 中的后续语句使用。
    decay = decay_rate ** (epoch // decay_epoch)
    # 遍历 optimizer.param_groups，每次将当前元素绑定给 param_group，然后执行循环体。
    for param_group in optimizer.param_groups:
        # 更新param_group['lr']（param_group['lr']）：计算或取得 decay，供当前 adjust_lr 中的后续语句使用。
        param_group['lr'] *= decay


# 定义 AvgMeter 类，继承 object；将相关状态与操作封装为可复用对象。
class AvgMeter(object):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, num=40):
        # 设置self.num（self.num）：计算或取得 num，供当前 __init__ 中的后续语句使用。
        self.num = num
        # 调用 self.reset，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self.reset()

    # 定义 reset 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def reset(self):
        # 设置self.val（self.val）：计算或取得 0，供当前 reset 中的后续语句使用。
        self.val = 0
        # 设置self.avg（self.avg）：计算或取得 0，供当前 reset 中的后续语句使用。
        self.avg = 0
        # 设置self.sum（self.sum）：计算或取得 0，供当前 reset 中的后续语句使用。
        self.sum = 0
        # 设置self.count（self.count）：计算或取得 0，供当前 reset 中的后续语句使用。
        self.count = 0
        # 设置self.losses（self.losses）：计算或取得 []，供当前 reset 中的后续语句使用。
        self.losses = []

    # 定义 update 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def update(self, val, n=1):
        # 设置self.val（self.val）：计算或取得 val，供当前 update 中的后续语句使用。
        self.val = val
        # 更新self.sum（self.sum）：计算或取得 val * n，供当前 update 中的后续语句使用。
        self.sum += val * n
        # 更新self.count（self.count）：计算或取得 n，供当前 update 中的后续语句使用。
        self.count += n
        # 设置self.avg（self.avg）：计算或取得 self.sum / self.count，供当前 update 中的后续语句使用。
        self.avg = self.sum / self.count
        # 将本次结果追加到 self.losses，保留现有列表记录供后续汇总。
        self.losses.append(val)

    # 定义 show 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def show(self):
        # 结束当前函数并将 torch.mean(torch.stack(self.losses[np.maximum(len(self.losses)-self.num, 0):])) 返回调用者，作为后续计算或判断的输入。
        return torch.mean(torch.stack(self.losses[np.maximum(len(self.losses)-self.num, 0):]))


# 定义 CalParams 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def CalParams(model, input_tensor):
    """
    Usage:
        Calculate Params and FLOPs via [THOP](https://github.com/Lyken17/pytorch-OpCounter)
    Necessarity:
        from thop import profile
        from thop import clever_format
    :param model:
    :param input_tensor:
    :return:
    """
    # 设置flops, params（flops, params）：计算或取得 profile(model, inputs=(input_tensor,))，供当前 CalParams 中的后续语句使用。
    flops, params = profile(model, inputs=(input_tensor,))
    # 设置flops, params（flops, params）：计算或取得 clever_format([flops, params], "%.3f")，供当前 CalParams 中的后续语句使用。
    flops, params = clever_format([flops, params], "%.3f")
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print('[Statistics Information]\nFLOPs: {}\nParams: {}'.format(flops, params))
    
# 定义 one_hot_encoder 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def one_hot_encoder(input_tensor,dataset,n_classes = None):
    # 设置tensor_list（tensor_list）：计算或取得 []，供当前 one_hot_encoder 中的后续语句使用。
    tensor_list = []
    # 检查条件 dataset == 'MMWHS'；仅条件成立时进入下方分支，否则继续检查后续分支。
    if dataset == 'MMWHS':  
        # 设置dict（dict）：计算或取得 [0,205,420,500,550,600,820,850]，供当前 one_hot_encoder 中的后续语句使用。
        dict = [0,205,420,500,550,600,820,850]
        # 遍历 dict，每次将当前元素绑定给 i，然后执行循环体。
        for i in dict:
            # 设置temp_prob（temp_prob）：计算或取得 input_tensor == i，供当前 one_hot_encoder 中的后续语句使用。
            temp_prob = input_tensor == i  
            # 将本次结果追加到 tensor_list，保留现有列表记录供后续汇总。
            tensor_list.append(temp_prob.unsqueeze(1))
        # 设置output_tensor（output_tensor）：沿指定维度拼接多个张量/数组；其他维度必须一致。
        output_tensor = torch.cat(tensor_list, dim=1)
        # 结束当前函数并将 output_tensor.float() 返回调用者，作为后续计算或判断的输入。
        return output_tensor.float()
    # 上述条件不成立时执行此备用分支。
    else:
        # 遍历 range(n_classes)，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(n_classes):
            # 设置temp_prob（temp_prob）：计算或取得 input_tensor == i，供当前 one_hot_encoder 中的后续语句使用。
            temp_prob = input_tensor == i  
            # 将本次结果追加到 tensor_list，保留现有列表记录供后续汇总。
            tensor_list.append(temp_prob.unsqueeze(1))
        # 设置output_tensor（output_tensor）：沿指定维度拼接多个张量/数组；其他维度必须一致。
        output_tensor = torch.cat(tensor_list, dim=1)
        # 结束当前函数并将 output_tensor.float() 返回调用者，作为后续计算或判断的输入。
        return output_tensor.float()    

# 定义 DiceLoss 类，继承 nn.Module；将相关状态与操作封装为可复用对象。
class DiceLoss(nn.Module):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, n_classes):
        # 调用 super，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        super(DiceLoss, self).__init__()
        # 设置self.n_classes（self.n_classes）：计算或取得 n_classes，供当前 __init__ 中的后续语句使用。
        self.n_classes = n_classes

    # 定义 _one_hot_encoder 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def _one_hot_encoder(self, input_tensor):
        # 设置tensor_list（tensor_list）：计算或取得 []，供当前 _one_hot_encoder 中的后续语句使用。
        tensor_list = []
        # 遍历 range(self.n_classes)，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(self.n_classes):
            # 设置temp_prob（temp_prob）：计算或取得 input_tensor == i # * torch.ones_like(input_tensor)，供当前 _one_hot_encoder 中的后续语句使用。
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            # 将本次结果追加到 tensor_list，保留现有列表记录供后续汇总。
            tensor_list.append(temp_prob.unsqueeze(1))
        # 设置output_tensor（output_tensor）：沿指定维度拼接多个张量/数组；其他维度必须一致。
        output_tensor = torch.cat(tensor_list, dim=1)
        # 结束当前函数并将 output_tensor.float() 返回调用者，作为后续计算或判断的输入。
        return output_tensor.float()

    # 定义 _dice_loss 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def _dice_loss(self, score, target):
        # 设置target（target）：计算或取得 target.float()，供当前 _dice_loss 中的后续语句使用。
        target = target.float()
        # 设置smooth（smooth）：计算或取得 1e-5，供当前 _dice_loss 中的后续语句使用。
        smooth = 1e-5
        # 设置intersect（intersect）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
        intersect = torch.sum(score * target)
        # 设置y_sum（y_sum）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
        y_sum = torch.sum(target * target)
        # 设置z_sum（z_sum）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
        z_sum = torch.sum(score * score)
        # 设置参与反向传播的损失（loss）：计算或取得 (2 * intersect + smooth) / (z_sum + y_sum + smooth)，供当前 _dice_loss 中的后续语句使用。
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        # 设置参与反向传播的损失（loss）：计算或取得 1 - loss，供当前 _dice_loss 中的后续语句使用。
        loss = 1 - loss
        # 结束当前函数并将 loss 返回调用者，作为后续计算或判断的输入。
        return loss

    # 定义 forward 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def forward(self, inputs, target, weight=None, softmax=False):
        # 检查条件 softmax；仅条件成立时进入下方分支，否则继续检查后续分支。
        if softmax:
            # 设置inputs（inputs）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
            inputs = torch.softmax(inputs, dim=1)
        # 设置target（target）：计算或取得 self._one_hot_encoder(target)，供当前 forward 中的后续语句使用。
        target = self._one_hot_encoder(target)
        # 检查条件 weight is None；仅条件成立时进入下方分支，否则继续检查后续分支。
        if weight is None:
            # 设置weight（weight）：计算或取得 [1] * self.n_classes，供当前 forward 中的后续语句使用。
            weight = [1] * self.n_classes
        #print(inputs)
        # 断言 inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())；不满足时立即报错，防止错误配置或张量继续传播。
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        # 设置class_wise_dice（class_wise_dice）：计算或取得 []，供当前 forward 中的后续语句使用。
        class_wise_dice = []
        # 设置参与反向传播的损失（loss）：计算或取得 0.0，供当前 forward 中的后续语句使用。
        loss = 0.0
        # 遍历 range(0, self.n_classes)，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(0, self.n_classes):
            # 设置Dice指标（dice）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            dice = self._dice_loss(inputs[:, i], target[:, i])
            # 将本次结果追加到 class_wise_dice，保留现有列表记录供后续汇总。
            class_wise_dice.append(1.0 - dice.item())
            # 更新参与反向传播的损失（loss）：计算或取得 dice * weight[i]，供当前 forward 中的后续语句使用。
            loss += dice * weight[i]
        # 结束当前函数并将 loss / self.n_classes 返回调用者，作为后续计算或判断的输入。
        return loss / self.n_classes


# 定义 calculate_metric_percase 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    # 检查条件 pred.sum() > 0 and gt.sum()>0；仅条件成立时进入下方分支，否则继续检查后续分支。
    if pred.sum() > 0 and gt.sum()>0:
        # 设置Dice指标（dice）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
        dice = metric.binary.dc(pred, gt)
        # 设置95% Hausdorff距离（hd95）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
        hd95 = metric.binary.hd95(pred, gt)
        # 设置jaccard（jaccard）：计算或取得 metric.binary.jc(pred, gt)，供当前 calculate_metric_percase 中的后续语句使用。
        jaccard = metric.binary.jc(pred, gt)
        # 设置asd（asd）：计算或取得 metric.binary.assd(pred, gt)，供当前 calculate_metric_percase 中的后续语句使用。
        asd = metric.binary.assd(pred, gt)
        # 结束当前函数并将 dice, hd95, jaccard, asd 返回调用者，作为后续计算或判断的输入。
        return dice, hd95, jaccard, asd
    # 检查条件 pred.sum() > 0 and gt.sum()==0；仅条件成立时进入下方分支，否则继续检查后续分支。
    elif pred.sum() > 0 and gt.sum()==0:
        # 原作者复现口径：假阳性空GT计为Dice=1、距离=0；并非推荐临床评价定义。
        # 结束当前函数并将 1, 0, 1, 0 返回调用者，作为后续计算或判断的输入。
        return 1, 0, 1, 0
    # 上述条件不成立时执行此备用分支。
    else:
        # 结束当前函数并将 0, 0, 0, 0 返回调用者，作为后续计算或判断的输入。
        return 0, 0, 0, 0

# 定义 calculate_dice_percase 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def calculate_dice_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    # 检查条件 pred.sum() > 0 and gt.sum()>0；仅条件成立时进入下方分支，否则继续检查后续分支。
    if pred.sum() > 0 and gt.sum()>0:
        # 设置Dice指标（dice）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
        dice = metric.binary.dc(pred, gt)
        # 结束当前函数并将 dice 返回调用者，作为后续计算或判断的输入。
        return dice
    # 检查条件 pred.sum() > 0 and gt.sum()==0；仅条件成立时进入下方分支，否则继续检查后续分支。
    elif pred.sum() > 0 and gt.sum()==0:
        # 结束当前函数并将 1 返回调用者，作为后续计算或判断的输入。
        return 1
    # 上述条件不成立时执行此备用分支。
    else:
        # 结束当前函数并将 0 返回调用者，作为后续计算或判断的输入。
        return 0


# 定义 test_single_volume 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def test_single_volume(image, label, net, classes, patch_size=[256, 256], test_save_path=None, case=None, z_spacing=1, save_png=False, progress=False):
    # Only standalone tests opt into stage logs; training Top-N keeps quiet.
    import logging
    import time
    started = time.monotonic()
    def stage(message):
        if progress:
            logging.info('TEST_STAGE case=%s %s elapsed=%.1fs', case, message, time.monotonic()-started)
    stage('inference_start')
    # 设置image, label（image, label）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    # 检查条件 len(image.shape) == 3；仅条件成立时进入下方分支，否则继续检查后续分支。
    if len(image.shape) == 3:
        # 设置prediction（prediction）：计算或取得 np.zeros_like(label)，供当前 test_single_volume 中的后续语句使用。
        prediction = np.zeros_like(label)
        # 遍历 range(image.shape[0])，每次将当前元素绑定给 ind，然后执行循环体。
        for ind in range(image.shape[0]):
            # 设置slice（slice）：计算或取得 image[ind, :, :]，供当前 test_single_volume 中的后续语句使用。
            slice = image[ind, :, :]
            # 设置x, y（x, y）：计算或取得 slice.shape[0], slice.shape[1]，供当前 test_single_volume 中的后续语句使用。
            x, y = slice.shape[0], slice.shape[1]
            # 检查条件 x != patch_size[0] or y != patch_size[1]；仅条件成立时进入下方分支，否则继续检查后续分支。
            if x != patch_size[0] or y != patch_size[1]:
                # 设置slice（slice）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)  # previous using 0
            # 设置input（input）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
            net.eval()
            # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
            with torch.no_grad():
                # 设置p1, p2, p3, p4（p1, p2, p3, p4）：计算或取得 net(input)，供当前 test_single_volume 中的后续语句使用。
                p1, p2, p3, p4 = net(input)
                # 设置四头融合前后模型输出（outputs）：计算或取得 p1 + p2 + p3 + p4，供当前 test_single_volume 中的后续语句使用。
                outputs = p1 + p2 + p3 + p4
                # 设置out（out）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                # 设置out（out）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
                out = out.cpu().detach().numpy()
                # 检查条件 x != patch_size[0] or y != patch_size[1]；仅条件成立时进入下方分支，否则继续检查后续分支。
                if x != patch_size[0] or y != patch_size[1]:
                    # 设置pred（pred）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                # 上述条件不成立时执行此备用分支。
                else:
                    # 设置pred（pred）：计算或取得 out，供当前 test_single_volume 中的后续语句使用。
                    pred = out
                # 设置prediction[ind]（prediction[ind]）：计算或取得 pred，供当前 test_single_volume 中的后续语句使用。
                prediction[ind] = pred
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置input（input）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
        net.eval()
        # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
        with torch.no_grad():
            # 设置p1, p2, p3, p4（p1, p2, p3, p4）：计算或取得 net(input)，供当前 test_single_volume 中的后续语句使用。
            p1, p2, p3, p4 = net(input)
            # 设置四头融合前后模型输出（outputs）：计算或取得 p1 + p2 + p3 + p4，供当前 test_single_volume 中的后续语句使用。
            outputs = p1 + p2 + p3 + p4
            # 设置out（out）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
            out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
            # 设置prediction（prediction）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
            prediction = out.cpu().detach().numpy()
    # 设置评估指标累计值（metric_list）：计算或取得 []，供当前 test_single_volume 中的后续语句使用。
    stage('metrics_start')
    metric_list = []
    for i in range(1, classes):
        if progress:
            stage('metric_organ_start label={}'.format(i))
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    stage('metrics_done')

    # 检查条件 test_save_path is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
    if test_save_path is not None:
        # NIfTI坐标仅为网格占位，并非原始物理空间；原始元数据尚待核实。
        # 导入 os，使后续代码可以访问对应库的接口。
        import os
        # 遍历 (("pred", prediction), ("img", image), ("gt", label))，每次将当前元素绑定给 name, volume，然后执行循环体。
        stage("nifti_write_start")
        for name, volume in (("pred", prediction), ("img", image), ("gt", label)):
            # 设置itk（itk）：计算或取得 sitk.GetImageFromArray(volume.astype(np.float32, copy=False))，供当前 test_single_volume 中的后续语句使用。
            itk = sitk.GetImageFromArray(volume.astype(np.float32, copy=False))
            # 调用 itk.SetSpacing，执行当前 test_single_volume 所需的操作；参数决定处理对象和行为。
            itk.SetSpacing((1, 1, z_spacing) if volume.ndim == 3 else (1, 1))
            # 调用 sitk.WriteImage，执行当前 test_single_volume 所需的操作；参数决定处理对象和行为。
            sitk.WriteImage(itk, os.path.join(test_save_path, case + "_" + name + ".nii.gz"))
            del itk
        # 检查条件 save_png and image.ndim == 3；仅条件成立时进入下方分支，否则继续检查后续分支。
        stage('nifti_write_done')
        if save_png and image.ndim == 3:
            stage('png_write_start slices={}'.format(image.shape[0]))
            # 导入 matplotlib.pyplot as plt，使后续代码可以访问对应库的接口。
            import matplotlib.pyplot as plt
            # 导入 matplotlib.colors as mcolors，使后续代码可以访问对应库的接口。
            import matplotlib.colors as mcolors
            # 从 segmentation_mask_overlay 引入 overlay_masks，供本文件的test_single_volume逻辑调用。
            from segmentation_mask_overlay import overlay_masks
            # 设置names（names）：计算或取得 ['red', 'darkorange', 'yellow', 'forestgreen', 'blue', 'purple', 'magenta', 'cyan', 'deeppink', 'chocolate', 'olive', 'd，供当前 test_single_volume 中的后续语句使用。
            names = ['red', 'darkorange', 'yellow', 'forestgreen', 'blue', 'purple', 'magenta', 'cyan', 'deeppink', 'chocolate', 'olive', 'deepskyblue', 'darkviolet']
            # 设置cmap（cmap）：初始化容器，随后按需要填充数据或记录。
            cmap = {k: mcolors.CSS4_COLORS[k] for k in sorted(mcolors.CSS4_COLORS) if k in names[:classes-1]}
            # 设置organs（organs）：计算或取得 ['aorta', 'gallbladder', 'left kidney', 'right kidney', 'liver', 'pancreas', 'spleen', 'stomach']，供当前 test_single_volume 中的后续语句使用。
            organs = ['aorta', 'gallbladder', 'left kidney', 'right kidney', 'liver', 'pancreas', 'spleen', 'stomach']
            # 遍历 range(image.shape[0])，每次将当前元素绑定给 index，然后执行循环体。
            for index in range(image.shape[0]):
                if index and index % 25 == 0:
                    stage('png_progress slices={}/{}'.format(index, image.shape[0]))
                # 遍历 (("gt", label[index]), ("pred", prediction[index]))，每次将当前元素绑定给 name, labels，然后执行循环体。
                for name, labels in (("gt", label[index]), ("pred", prediction[index])):
                    # 设置fig（fig）：计算或取得 overlay_masks(image[index], [labels == i for i in range(1, classes)],，供当前 test_single_volume 中的后续语句使用。
                    fig = overlay_masks(image[index], [labels == i for i in range(1, classes)],
                                        # 设置真实标签批次（labels）：计算或取得 organs if classes == 9 else [str(i) for i in range(1, classes)], colors=cmap, mask_alpha=0.5)，供当前 test_single_volume 中的后续语句使用。
                                        labels=organs if classes == 9 else [str(i) for i in range(1, classes)], colors=cmap, mask_alpha=0.5)
                    # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
                    try:
                        # 调用 fig.savefig，执行当前 test_single_volume 所需的操作；参数决定处理对象和行为。
                        fig.savefig(os.path.join(test_save_path, f"{case}_{index}_{name}.png"), bbox_inches="tight", dpi=300)
                    # 不论前面的操作成功还是抛出异常，均执行此处的清理步骤。
                    finally:
                        # 调用 plt.close，执行当前 test_single_volume 所需的操作；参数决定处理对象和行为。
                        plt.close(fig)
            stage('png_write_done')
    # 结束当前函数并将 metric_list 返回调用者，作为后续计算或判断的输入。
    return metric_list

# 定义 val_single_volume 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def val_single_volume(image, label, net, classes, patch_size=[256, 256], test_save_path=None, case=None, z_spacing=1):
    # 设置image, label（image, label）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    # 检查条件 len(image.shape) == 3；仅条件成立时进入下方分支，否则继续检查后续分支。
    if len(image.shape) == 3:
        # 设置prediction（prediction）：计算或取得 np.zeros_like(label)，供当前 val_single_volume 中的后续语句使用。
        prediction = np.zeros_like(label)
        # 遍历 range(image.shape[0])，每次将当前元素绑定给 ind，然后执行循环体。
        for ind in range(image.shape[0]):
            # 设置slice（slice）：计算或取得 image[ind, :, :]，供当前 val_single_volume 中的后续语句使用。
            slice = image[ind, :, :]
            # 设置x, y（x, y）：计算或取得 slice.shape[0], slice.shape[1]，供当前 val_single_volume 中的后续语句使用。
            x, y = slice.shape[0], slice.shape[1]
            # 检查条件 x != patch_size[0] or y != patch_size[1]；仅条件成立时进入下方分支，否则继续检查后续分支。
            if x != patch_size[0] or y != patch_size[1]:
                # 设置slice（slice）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)  # previous using 0
            # 设置input（input）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
            net.eval()
            # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
            with torch.no_grad():
                # 设置p1, p2, p3, p4（p1, p2, p3, p4）：计算或取得 net(input)，供当前 val_single_volume 中的后续语句使用。
                p1, p2, p3, p4 = net(input)
                # 设置四头融合前后模型输出（outputs）：计算或取得 p1 + p2 + p3 + p4，供当前 val_single_volume 中的后续语句使用。
                outputs = p1 + p2 + p3 + p4
                # 设置out（out）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                # 设置out（out）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
                out = out.cpu().detach().numpy()
                # 检查条件 x != patch_size[0] or y != patch_size[1]；仅条件成立时进入下方分支，否则继续检查后续分支。
                if x != patch_size[0] or y != patch_size[1]:
                    # 设置pred（pred）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                # 上述条件不成立时执行此备用分支。
                else:
                    # 设置pred（pred）：计算或取得 out，供当前 val_single_volume 中的后续语句使用。
                    pred = out
                # 设置prediction[ind]（prediction[ind]）：计算或取得 pred，供当前 val_single_volume 中的后续语句使用。
                prediction[ind] = pred
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置input（input）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
        net.eval()
        # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
        with torch.no_grad():
            # 设置p1, p2, p3, p4（p1, p2, p3, p4）：计算或取得 net(input)，供当前 val_single_volume 中的后续语句使用。
            p1, p2, p3, p4 = net(input)
            # 设置四头融合前后模型输出（outputs）：计算或取得 p1 + p2 + p3 + p4，供当前 val_single_volume 中的后续语句使用。
            outputs = p1 + p2 + p3 + p4
            # 设置out（out）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
            out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
            # 设置prediction（prediction）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
            prediction = out.cpu().detach().numpy()
    # 设置评估指标累计值（metric_list）：计算或取得 []，供当前 val_single_volume 中的后续语句使用。
    metric_list = []
    # 遍历 range(1, classes)，每次将当前元素绑定给 i，然后执行循环体。
    for i in range(1, classes):
        # 将本次结果追加到 metric_list，保留现有列表记录供后续汇总。
        metric_list.append(calculate_dice_percase(prediction == i, label == i))
    # 结束当前函数并将 metric_list 返回调用者，作为后续计算或判断的输入。
    return metric_list
