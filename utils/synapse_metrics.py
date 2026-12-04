"""CASCADE病例/器官宏平均：与独立测试使用同一聚合口径。"""
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np

# 定义 summarize_volume_metrics 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def summarize_volume_metrics(case_metrics, num_classes):
    # 设置values（values）：计算或取得 np.asarray(case_metrics, dtype=np.float64)，供当前 summarize_volume_metrics 中的后续语句使用。
    values = np.asarray(case_metrics, dtype=np.float64)
    # 检查条件 values.ndim != 3 or values.shape[0] == 0 or values.shape[1:] != (num_classes - 1, 4)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1:] != (num_classes - 1, 4):
        # 显式抛出异常 ValueError("Expected [cases, foreground classes, dice/hd95/iou/assd]")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Expected [cases, foreground classes, dice/hd95/iou/assd]")
    # 检查条件 np.isinf(values).any() or not np.isfinite(values[:, :, [0, 2]]).all()；仅条件成立时进入下方分支，否则继续检查后续分支。
    if np.isinf(values).any() or not np.isfinite(values[:, :, [0, 2]]).all():
        # 显式抛出异常 ValueError("Invalid full metrics")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Invalid full metrics")
    # 原作者空掩膜规则产生有限值；先病例平均，再器官平均。
    # 保留NaN处理以兼容独立的历史指标输入。
    # 设置count（count）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    count = np.sum(np.isfinite(values), axis=0)
    # 设置per_class（per_class）：计算或取得 np.divide(np.nansum(values, axis=0), count,，供当前 summarize_volume_metrics 中的后续语句使用。
    per_class = np.divide(np.nansum(values, axis=0), count,
                          # 设置out（out）：计算或取得 np.full(count.shape, np.nan, dtype=np.float64), where=count > 0)，供当前 summarize_volume_metrics 中的后续语句使用。
                          out=np.full(count.shape, np.nan, dtype=np.float64), where=count > 0)
    # 结束当前函数并将 per_class, per_class.mean(axis=0), count 返回调用者，作为后续计算或判断的输入。
    return per_class, per_class.mean(axis=0), count
