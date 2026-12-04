# 变更记录
起始commit d3f050ad6337ef1d8213367eefb5e141bcf2ce75。第一批 bf9036acba00d372cceb177c439909bafbbab5e2。第二批修改：lib/experiment_paths.py 新增按核心参数分层、config.json与严格检查；Synapse trainer 增加独立验证Top-N、有限步训练、每轮train()；测试保留四头求和、追加病例CSV和可选EMCAD配色overlay，figure finally关闭；ACDC显式变体和checkpoint；Polyp训练与测试分开并保存二值预测；sh共七个脚本统一启动。未改CASCADE解码器及PVT/ViT核心算子。行为变化：标签语义、选择数据集及空掩膜指标会改变旧结果，历史结果不能直接混用。全部运行验收尚未完成，参考EMCAD只读。

## 后台启动适配
七个 Shell 文件统一默认后台执行，launch.sh 同步 CUDA 预检后使用 nohup 直接启动 Python，记录真实 PID、独立 RUN_ID 和项目根 logs/ 日志；追加简短启动检查。未修改网络、训练超参数、数据划分或权重目录。未启动真实训练/测试。

## 补充需求修订
按原作者README与trainer.py恢复Synapse 18/12及test_vol选best机制，移除强制独立valid_vol。历史记录中的独立验证要求已被本节取代。公共预处理和格式转换默认路径迁移至上四级共享根；训练输出仍在项目内，追加encoder、optimizer和TransCASCADE特有skip/vitpatch层。六个入口和统一启动器继续nohup后台运行；新增install_cascade.sh、兼容依赖清单、安装日志和运行时验证。整仓逐行200字注释未完成，真实服务器测试未执行。

## Synapse Top-N与Conda配置
移植EMCAD两阶段在线筛选机制，保持CASCADE四头聚合；加入只读评价保护、榜单及历史、指标文件名。六个训练/测试Shell显式提供Conda配置并自动激活。默认N=6、门槛0%，关闭模式仅best。未运行真实GPU训练。

## 多种子串行调度
新增sh/run_seed_queue.sh及launch内部等待模式，复用现有三种训练入口；默认后台，按种子依次等待Python退出，记录失败策略、队列/单次退出码、日志及PID。无模型、数据、训练参数、Top-N和测试入口行为变更。

## 调度统一复查
补齐训练后测试/纯测试的串行队列、当前运行receipt及显式checkpoint映射、同用户同物理GPU flock队列互斥、取消单次启动固定sleep；修复Polyp训练内部共享日志及Synapse/ACDC重复测试共享日志。默认训练队列保持EMCAD行为，未修改网络、优化器、损失、数据划分或Synapse Top-N。

## 允许重复种子
取消队列重复seed限制，增加queue_item序号用于状态、阶段日志receipt、错误记录及重复Polyp测试输出隔离。保持种子取值范围、串行等待、GPU队列锁、原训练超参数及Synapse专属Top-N不变。

## 重复种子使用实际启动时间
每个队列任务在真正开始时获取服务器秒级时间戳，日志receipt及Polyp测试输出以该时间命名；仅同秒同seed路径已经存在时追加任务序号，不添加等待。状态表保留序号辅助追踪。既有权重分层和单次日志高精度时间戳保持不变。

## 启动参数与权重溯源
集中增强experiment_paths.record，保持已有config顶层结构；新增运行环境、实际资产身份、日志反查、模型/优化器/loader实际配置、独立测试配置及Shell命令同步输出。未修改网络、训练超参数、评价指标、Top-N及队列逻辑。

## 实际文件加载审计
新增lib/file_load_audit.py，在既有权重应用、checkpoint配置、数据清单及实际样本读取后输出成功事件，失败记录路径及异常且继续抛出。每次运行独立file_loads.jsonl和跨worker首次成功去重，不改变加载参数、网络结构、训练、评价、Top-N或队列逻辑。


## 2026-12-04 Dice-only与论文全部七数据集
移除三个任务的Loss权重排名开关、参数和代码，保留Loss训练及epoch日志、Synapse Dice Top-N及两位小数文件名、SAVE_LAST。新增lib/polyp_protocol.py和paper训练/测试选项，保留internal模式；原作者联合训练布局、五个测试集同一权重、数量/配对/精确图像哈希预检、逐样本及汇总CSV、队列自动恢复协议；不按测试指标筛选模型，不修改网络结构。完整真实GPU验收尚未进行。


## 2026-12-04 作者协议恢复
paper默认恢复完整联合训练、五测试集逐图Soft Dice加权选best，最终测试同一Best；不再默认固定末轮或拆分独立val。internal仅显式非论文对照。Synapse/ACDC默认TransCASCADE；ACDC恢复0.8初始Dice门槛，Synapse非Top-N恢复>=。保留上四级共享路径、Top-N、SAVE_LAST、日志队列；未改网络模块。测试参与选权重明确记录，不称独立盲测。未真实GPU验收。


## CASCADE 专用息肉内部划分目录
Python 与 Shell 的默认内部划分根统一改为 `data/polyp/cascade_polyp_target`，与其他模型隔离；训练、测试通过统一根解析，队列继续恢复实际训练配置。作者 paper 协议的 TrainDataset/TestDataset 不变，保留显式路径覆盖。不修改网络结构、数据划分内容或评价逻辑。

## CASCADE 作者协议专用数据目录
默认 paper 模式的训练目录从 `data/polyp/TrainDataset` 改为 `data/polyp/cascade_polyp_TrainDataset`，测试目录从 `data/polyp/TestDataset` 改为 `data/polyp/cascade_polyp_TestDataset`。官方数据包解压后仅重命名这两个目录，保留内部文件和五个测试子目录；上四级共享根、显式根覆盖、internal 目录、训练及 Best 选择规则均不变。

## ACDC最低门槛取消与Polyp持久化Top-N
ACDC保存首个有效验证结果及后续严格刷新历史最高Dice的best.pth；0.8仅作日志参考。Polyp新增独立在线Top-N，默认启用、N=6、门槛0%，复用原选择Dice，不增加评价前向；历史入榜权重永久保留，manifest只列当前N名，全程轨迹及入榜事件持久化。保留作者全局best、历史best、最终测试及last开关。明确诊断候选与论文best的区别。修正internal Shell入口显式传递协议参数。未修改网络、损失或数据划分。

## ACDC可配置Top-N及门槛未达兜底
ACDC新增独立Top-N三参数，默认1/6/80.0%，仅原验证Dice排名，历史入榜权重永久保留。实时榜单为空也持续维护全局best.pth，最终队列仍用全局best；不增加评价前向或读取测试集。复用Polyp归档实现，保持原Polyp接口与日志名。

## Polyp仅保留当前Top-N权重
按用户修订，Polyp实时榜单淘汰即删除对应pth，历史指标及入榜日志不删除；Top-N开启时停止额外逐轮历史best副本，独立全局best和可选last保留，关闭Top-N时恢复原作者保存方式。ACDC及Synapse的保留策略不变；不清理以前实验目录。

## ACDC仅保留当前Top-N权重
ACDC与Polyp统一取消历史淘汰权重保留分支；仅删除本次实验实时榜单淘汰的候选pth，保留全局best.pth、可选last.pth及历史指标。默认80%入榜门槛和未达门槛兜底不变；不清理已有实验目录。

## CASCADE一键环境安装修复
NumPy 1.24.4兼容MedPy 0.5.1；Conda预编译数值/医学依赖共同求解，原作者PyTorch/cu113不变。共享动态Conda路径，现有环境默认只验收、受管环境可显式修复。增加真实两模型合成GPU训练步和MedPy指标验收，失败不打印成功。未在真实3090Ti执行安装。

## 国内镜像优先
Conda/PyPI改清华镜像，PyTorch精确cu113 wheel优先上海交大、南京大学备用，官方源显式启用；支持本地wheelhouse、关闭Conda notices并限制重试。不改变依赖版本和验收逻辑。

## 修复社区镜像terms.json超时
安装进程禁用外部Conda插件，使用内置classic求解器；南大/中科大/清华repodata探测及实际安装失败切换，普通pip依赖支持国内备用镜像。失败不删除或覆盖未知前缀，不更改核心版本和验收。

## 一键恢复大文件下载
受管环境默认续装，精确基础依赖已存在则跳过Conda求解；Torch/torchvision使用阿里云及上海交大直接wheel URL、源独立断点、固定SHA256、超时和失败切换；默认拒绝国外重定向，保留缓存至验收成功。未改模型或核心依赖版本。

## 取消同一用户同卡队列互斥
删除run_seed_queue.sh按用户及GPU创建的锁目录、flock依赖、外层及worker锁检查和退出码73拒绝逻辑。同卡多队列可直接并发；保持队列内部串行、独立运行标识与进程组取消。安装器环境保护锁不变。同步运行文档与回归测试；旧互斥描述仅为历史记录。

### 2026-12-05：MedPy ASSD 兼容性修复

将 MedPy 从 0.5.1 固定升级到 0.5.2（修复 #131），同步更新 Conda 安装版本、pip 依赖锁定、环境及项目验收。新增不等表面点数三维掩膜 ASSD 数值回归测试；PyTorch、NumPy、SciPy、模型结构、损失函数及 Top-N 逻辑保持不变。历史安装记录中的 0.5.1 不再是当前版本。远程代码已更新，真实服务器安装和训练仍需执行验证。
