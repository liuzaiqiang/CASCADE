"""CASCADE病例/器官宏平均：与独立测试使用同一聚合口径。"""
import numpy as np

def summarize_volume_metrics(case_metrics, num_classes):
    values = np.asarray(case_metrics, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1:] != (num_classes - 1, 4):
        raise ValueError("Expected [cases, foreground classes, dice/hd95/iou/assd]")
    if np.isinf(values).any() or not np.isfinite(values[:, :, [0, 2]]).all():
        raise ValueError("Invalid full metrics")
    # 已有CASCADE协议：空表面距离为NaN；先病例平均（跳过未定义距离），再器官平均。
    # 某器官所有病例均无定义距离时整体距离仍为NaN，不将其改成0。
    count = np.sum(np.isfinite(values), axis=0)
    per_class = np.divide(np.nansum(values, axis=0), count,
                          out=np.full(count.shape, np.nan, dtype=np.float64), where=count > 0)
    return per_class, per_class.mean(axis=0), count
