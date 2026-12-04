# 复现配置（代码默认值，非真实运行记录）
|任务|变体默认|尺寸|batch|epoch|LR|
|---|---|---:|---:|---:|---:|
|Synapse|TransCASCADE（作者默认；PVT-CASCADE可选）|224|24|150|1e-4|
|ACDC|TransCASCADE（可显式PVT）|224|12|150|1e-4|
|Polyp/ColonDB|PVT-CASCADE|352|16|100|1e-4|
多分类沿用作者四头各0.3 CE + 0.7 Dice、四项相加、AdamW、固定LR；二分类保留作者四头structure loss、多尺度0.75/1/1.25、clip 0.5、AdamW。不同模型不强制同一超参数。原作者论文WACV 2023、正式PDF的完整逐页审查未完成。原论文ColonDB为外部泛化比较，当前内部划分不能与其数值直接比较。测试距离现为网格单位，空掩膜距离NaN，不得称mm。预训练PVT严格检查键，分类头可例外；真实匹配率尚未测得。作者CalParams为THOP，尚未接入统一入口或完成覆盖率核查。

Synapse采用作者18/12病例协议，test_vol用于逐轮选best。实验路径：model_pth/family/dataset_*/model_*/encoder_*/img_*/batch_*/epochs_*/optimizer_*/lr_*/[skip_*/vitpatch_*/]seed_*/timestamp。测试显式选择checkpoint。环境核心版本沿用原README：Python 3.8 / torch 1.11.0+cu113 / torchvision 0.12.0+cu113；其余兼容性固定值见requirements-cascade-cu113.txt，未实装验收。

Synapse Top-N: enabled=1, size=6, threshold_percent=0.0；仅基础Dice排名，入榜后二次完整12例评价。关闭时只保留best。参考EMCAD但不改CASCADE四头聚合及空表面NaN协议。


## 最新：WACV 2023论文协议
Table 1: PVT-CASCADE Synapse Dice81.06/HD95 20.23/mIoU70.88/ASD3.61；TransCASCADE 82.68/17.34/73.48/2.83。Table 2 ACDC Dice91.46/91.63。Table 3 PVT-CASCADE Dice/mIoU百分数：Kvasir92.58/87.76，ClinicDB94.34/89.98，ColonDB82.54/74.53，CVC-300 90.47/83.79，ETIS80.07/72.58；均五次平均。Synapse 224/24/150，ACDC 224/12/150，Polyp352/16/100，AdamW LR/WD 1e-4。仅Dice筛选，训练Loss仅训练与日志；论文息肉联合训练默认完全采用作者五测试集Soft Dice加权选择Best（不是独立盲测）；internal是显式非论文对照。此前有关空掩膜NaN的说明为历史版本，当前作者口径见专项报告。
