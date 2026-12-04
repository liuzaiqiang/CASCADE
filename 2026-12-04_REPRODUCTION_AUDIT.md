# 历史审计报告（已被本日后续改造覆盖）
此前的Loss筛选功能已删除；当前运行说明以docs/HOW_TO_RUN.md末尾为准。以下记录为历史版本，不代表当前配置。

# 2026-12-04 CASCADE复现专项审计

范围：仅 liuzaiqiang/CASCADE/codex_fix_1。初始分支头 b2c836cd282e12384d8744fd5dc5e4cab33d1ab5；EMCAD_20261117/261129_DySampledtscy_PointRendkndxh 仅读取参考，未写入。原论文 WACV 2023 Medical Image Segmentation via Cascaded Attention Decoding，官方仓库 https://github.com/SLDGroup/CASCADE 。该仓库包含PVT-CASCADE和TransCASCADE两个变体。原作者环境Python3.8/PyTorch1.11/torchvision0.12，原作者Synapse结果81.06/20.23与82.68/17.34（Dice百分比/HD95），不是本分支运行结果。

## 已核对及修复
- P1：Top-N原先仅支持Dice；新增selection_metric=dice/loss，默认dice，Loss使用每轮按样本加权的训练损失平均值。Loss模式不采用测试Dice门槛，严格小于末位才入榜，同分保留早轮。每轮仍对12例只读计算Dice；入榜后重新计算四指标。Loss不断严格下降时会每轮触发完整评价，不虚称有节省。ACDC和Polyp没有Top-N。
- P1：原先utils/utils.py空掩膜规则偏离上游，已恢复原作者规则：非空预测/空GT为1,0,1,0；空预测为0,0,0,0。非空两方沿用MedPy。此口径不是推荐的假阳性评价定义。公平比较必须额外统一所有模型的正式评价规则，且明确标注作者口径。历史实验结果不能混用。
- P2：文件名四位小数改为两位小数，实际排序不舍入；manifest保存选择划分、排名损失及Dice。SAVE_LAST默认1，末轮额外last.pth，不计入Top-N。ACDC/Polyp保留原有best机制，新增Loss选择。原作者Synapse和ACDC保存最后一轮，Polyp原先每轮覆盖last。
- P2：安装脚本支持动态conda base与自定义完整CONDA_ENV_PREFIX，保护已有目录；实际安装未运行。
- P1：原测试入口拒绝所有冒烟权重，无法完成训练—加载—导出接口测试；新增显式SMOKE_TEST模式，限制1..11病例、隔离输出、禁止把冒烟权重当正式测试；未实际执行。
- 已有功能源码确认：项目根上四级data/pretrained_pth；独立超参数目录与微秒时间戳；后台nohup及PID；串行队列允许重复seed；config.json与权重文件身份、实际加载日志；9类公共Synapse器官映射；npz/h5上下文关闭；PNG figure finally close；read_only_evaluation中的eval/no_grad和参数版本、梯度与BN缓冲区检查。以上是代码阅读，不是运行验收。
- 未改变编码器、CASCADE解码器、四头Logits相加、训练损失权重、学习率、作者默认输入尺寸或数据划分。

## 真实执行测试
CPU环境PyTorch 2.10.0+cpu、CUDA不可用。Git直接clone因DNS失败，使用GitHub连接读取及写入。手工复制新utils/synapse_candidate_selection.py，git hash-object与远程blob 7b81a7be2ce163078fd09b0d0767e7e5b69df4cd完全一致。实际执行300 epoch纯逻辑模拟：Dice/Loss各自N=1/5/10共6组，每轮对比理论排序并检查临时目录剩余权重名，全部PASS。固定示例命名、Dice门槛、NaN拒绝、Loss忽略Dice阈值PASS。复制空掩膜函数片段，三种空掩膜分支PASS；未运行完整MedPy模块。更新tests/test_synapse_topn.py，完整测试文件未执行。

## 仍未验收
P0/P1完整工程审计未结束，不能给出全仓问题数或声称不存在P0。没有真实数据/预训练权重/GPU，模型实例化、前向、反向、短训练、独立测试、PNG/NIfTI导出、完整依赖及显存/耗时均NOT RUN或BLOCKED。未完成全仓语法检查、逐行200字注释、跨模型可视化、所有指标统一及真实复杂度测量。现有模型知识文档docs/CASCADE_MODEL_GUIDE.md保留，未重新逐项核验是否达到用户5000字要求。当前脚本中的max_iterations不是Synapse训练终止条件，实际由max_epochs控制。未完整验证颜色逐标签与EMCAD完全一致，未核对真实物理spacing，HD95为网格单位。作者的18/12协议中Dice筛选使用12例测试标签，属于测试参与模型选择，不是独立无偏测试；eval/no_grad只保证常规计算不更新参数和BN，并不能消除选择偏差。Loss模式同样不允许看测试结果再修改超参数。Polyp内部ColonDB划分与论文跨域测试不同，应独立报告。

运行命令见docs/HOW_TO_RUN.md末尾2026-12-04更新。先运行冒烟及真实显存预检，不建议直接启动正式长训练。未启动正式训练、未改动EMCAD、未删除历史实验结果。
