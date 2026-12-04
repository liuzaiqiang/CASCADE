# CASCADE 启动说明（未通过正式训练验收）
先激活独立环境，原作者推荐 Python 3.8 / PyTorch 1.11 / torchvision 0.12。根据GPU驱动选择官方CUDA构建，不要覆盖可用EMCAD环境。依赖见 requirements.txt。当前提交未执行真实数据及GPU测试。
```bash
git fetch origin
git switch codex_fix_1
git pull --ff-only origin codex_fix_1
python -m compileall -q lib utils train_synapse.py test_synapse.py train_ACDC.py test_ACDC.py train_polyp.py test_polyp.py trainer.py
for f in sh/*.sh; do bash -n "$f" || exit; done
```
默认公共路径相对于项目根上四级：data/Synapse、data/ACDC、data/polyp/target/ColonDB、pretrained_pth/pvt/pvt_v2_b2.pth。ViT在pretrained_pth/vit/imagenet21k。可通过 DATA_ROOT、PRETRAINED_ROOT、PRETRAINED_WEIGHT 显式覆盖。
Synapse 按原作者README和trainer.py使用18个训练病例、12个test_vol病例；只检查train.txt/test_vol.txt及对应NPZ/H5，不要求valid_vol.txt或valid_vol_h5。每轮在12病例上评价并选best，报告必须说明该集合参与模型选择，不是独立盲测。
```bash
SMOKE_TEST=1 bash sh/start_train_synapse.sh
# 仅当验收通过之后才执行：
bash sh/start_train_synapse.sh
# 最终测试：
CHECKPOINT=/actual/run/epoch_087_dice_81.23_hd95_19.12.pth SAVE_PNG=1 bash sh/start_test_synapse.sh
DATASET_NAME=ColonDB bash sh/start_train_polyp.sh
DATASET_NAME=ColonDB CHECKPOINT=/actual/run/PolypPVT-CASCADE.pth bash sh/start_test_polyp.sh
bash sh/start_train_acdc.sh
CHECKPOINT=/actual/run/best.pth bash sh/start_test_acdc.sh
```
ColonDB、ACDC暂未提供有限步数冒烟选项，不能视为已经验证；ACDC和ColonDB独立验证在训练内部执行，Synapse遵从作者18/12协议。完整恢复优化器断点、跨模型效果图、统一评价、显存测量仍未实现。Synapse冒烟权重不可用于正式结果。六个训练/测试入口均默认通过 nohup 后台运行，直接 bash 启动即可，不必额外添加 nohup 或 &。启动前同步检查 CUDA；通过后打印 RUN_ID、PID、PID_FILE、LOG_FILE。日志和 PID 文件集中存放于项目根 logs/。不要在缺失所需数据划分、权重、环境或未验收时执行完整训练。完整checkpoint测试要求同目录config.json。

模型合成数据检查（独立于训练，不读取真实数据，不保存正式权重）：
```bash
python -m tools.preflight --task synapse --batch 24 --device cuda --complexity
python -m tools.preflight --task polyp --batch 16 --device cuda
python -m tools.preflight --task acdc --batch 12 --device cuda
```
以上仅覆盖PVT-CASCADE变体；ACDC默认TransCASCADE不能据此判为通过。显存不足应明确调整配置并重新测量，不要自动改batch。--synthetic-no-pretrain 仅用于合成调试，不得用于正式复现。测试脚本已阻止 Synapse 冒烟权重进入正式测试。

## 后台任务管理
启动器只负责提交后台任务，返回不代表训练成功。启动后若程序退出，查看日志中的异常；立即退出的错误会尽量由启动器报告退出码（无固定sleep），后续异步退出没有单独的退出码文件。PID 文件保留历史记录，不能仅凭文件存在判断进程仍在运行。
```bash
# 使用启动时打印的实际路径和 PID
ls -lt logs/*.log logs/*.pid
tail -f logs/<RUN_ID>.log
ps -p <PID> -o pid,ppid,stat,etime,args
# 停止任务前核实 PID 对应的命令及 RUN_ID，避免 PID 复用误杀。
# Linux 下可以核对进程环境（将下方数字替换为实际 PID）：
tr '\0' '\n' < /proc/12345/environ | grep '^RUN_ID='
kill -TERM 12345
```
Ctrl+C 退出 tail -f 不会停止后台 Python 任务。停止训练前应考虑尚未保存的权重和日志。启动器不自动杀死其他实验或覆盖历史日志。

## RTX 3090 Ti 环境安装
```bash
bash sh/install_cascade.sh
# 按启动输出的日志路径查看，出现 INSTALL SUCCESS 且 exit_code=0 后再激活
conda activate cascade
```
默认后台安装，保留独立安装日志、PID、最终退出码、pip-freeze与conda-explicit。原作者明确要求Python 3.8、PyTorch 1.11.0、torchvision 0.12.0，requirements指定cu113。其他版本为兼容性选型，实际安装与模型运行尚未验证。默认不覆盖同名环境，不修改base或EMCAD。可用CONDA_BASE、CONDA_CHANNEL、PIP_INDEX、TORCH_INDEX、MMCV_WHEELS覆盖下载配置。Python 3.8已经停止官方维护，本环境仅供历史模型复现。

## Synapse在线Top-N与只读评价
参考EMCAD 49ad12e 的trainer.py、utils/synapse_candidate_selection.py。仅Synapse启用，ACDC/Polyp原流程不变。每轮训练后完整12例Dice，符合门槛且能入榜才重新完整12例计算Dice/HD95/IoU/ASSD。排序只看基础Dice，平分不挤掉已满榜单的旧候选。默认开启、N=6、阈值0%（不套用EMCAD的84.10%）。开启时仅保存Top-N文件；关闭时仅严格刷新best.pth，不再额外保存周期权重，与参考模式一致。历史CSV/JSONL保留已淘汰候选；manifest是当前榜单。HD95以网格单位记录，空表面未定义距离为nan，JSON为null，不伪造0。冒烟模式关闭Top-N。所有评价通过eval/no_grad与参数版本、梯度、buffer检查；未使用optimizer、未反向、未重载权重。评价集参与选权重，不是独立盲测。
```bash
SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=6 SYNAPSE_TOPK_DICE_THRESHOLD=0.0 bash sh/start_train_synapse.sh
SYNAPSE_TOPK_ENABLED=0 bash sh/start_train_synapse.sh
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/cascade bash sh/start_train_synapse.sh
# 已激活正确环境且希望跳过脚本激活时，两项必须显式设空：
CONDA_BASE= CONDA_ENV_PREFIX= bash sh/start_train_synapse.sh
```
六个训练/测试入口顶部均提供可修改的Conda路径默认值（/home/mlf/anaconda3及其envs/cascade），launch.sh执行真正激活；外部变量优先。安装脚本仍用于创建新环境，不强制激活待创建环境。

## 同模型多种子连续训练
参考EMCAD sh/run_seed_queue.sh；CASCADE现有wrapper使用exec，不能source后直接wait，因此新增内部CASCADE_QUEUE_WAIT模式，默认单次启动行为不变。队列复用对应start_train脚本，仅逐次设置SEED，等待实际Python退出才启动下一个seed。整条队列默认nohup后台运行；默认QUEUE_MODE=train仅训练；可选train-test依次训练与独立测试，或test执行显式权重的测试队列；不按测试指标挑选种子。Synapse Top-N保持原样；ACDC、Polyp不新增Top-N。

```bash
bash sh/run_seed_queue.sh synapse 2222 3407 5678
bash sh/run_seed_queue.sh acdc 2222 3407 5678
DATASET_NAME=ColonDB bash sh/run_seed_queue.sh polyp 2222 3407 5678
CUDA_DEVICE=1 MODEL_VARIANT=PVT-CASCADE bash sh/run_seed_queue.sh acdc 2222 3407
CONTINUE_ON_ERROR=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/cascade bash sh/run_seed_queue.sh synapse 2222 3407
```
所有种子必须是0..4294967295的非负十进制整数（不带前导零），队列内允许重复，同一seed每出现一次就执行一个独立任务。每个任务实际启动时获取服务器秒级时间戳YYYYMMDD_HHMMSS，日志定位文件和Polyp测试输出使用该时间戳；状态表保留queue_item序号用于追踪。仅同seed同秒产生路径冲突时追加任务序号，不等待、不限制重复种子。训练权重和单次日志仍沿用已有独立时间戳。纯测试模式重复同一seed时使用映射中该seed的同一权重，分别测试并保存独立结果。队列参数仅接受数据集类型和种子列表；其他配置使用已有环境变量或修改所选启动器，避免附加--seed覆盖实际队列种子。默认首个失败即停止，CONTINUE_ON_ERROR=1继续其余seed但最终返回非零状态。logs/seed_queue_*.log、.pid、.status.tsv、.exit_code记录队列状态；单次日志仍独立，队列内已实际启动的Python进程正常退出或报错退出后还生成对应.exit_code；启动前预检失败或强制终止时以队列状态和日志为准。模型目录沿用已有seed层与时间戳，互不覆盖。终止队列使用启动时打印的QUEUE_PID（先核对PID身份），kill -TERM PID会通知当前训练进程组并停止后续种子；SIGKILL无法触发清理或写最终退出码。同一Linux用户在同一服务器上的CASCADE队列按物理GPU编号flock互斥（包括其他CASCADE项目副本），不同卡允许并行。此锁不约束手工单次任务、其他用户或其他项目。真实训练和服务器环境仍须单独验收。

回归测试（Linux，仅模拟Python训练进程，不读取真实数据、不使用GPU）：`python -m unittest discover -s tests -p test_seed_queue.py`。

### 训练与测试连续队列（新）
```bash
# 默认只训练，与EMCAD原队列一致
bash sh/run_seed_queue.sh synapse 2222 3407 5678
# 每个seed先训练，再独立测试，测试退出后才运行下一个seed
QUEUE_MODE=train-test CUDA_DEVICE=0 bash sh/run_seed_queue.sh synapse 2222 3407 5678
QUEUE_MODE=train-test CUDA_DEVICE=1 bash sh/run_seed_queue.sh acdc 2222 3407
DATASET_NAME=ColonDB QUEUE_MODE=train-test bash sh/run_seed_queue.sh polyp 2222 3407
# 纯测试：每行seed<TAB>绝对权重路径（无表头，支持#注释），必须与config.json中的seed一致
QUEUE_MODE=test CHECKPOINT_MAP=/absolute/checkpoints.tsv bash sh/run_seed_queue.sh synapse 2222 3407
```
train-test按当前训练日志唯一RUN_OUTPUT和config.json定位权重：Synapse Top-N开启时取现存manifest第一名，关闭时best.pth；ACDC best.pth；Polyp PolypPVT-CASCADE.pth。没有候选或权重缺失直接失败，不扫描其他实验、不重新按测试结果排名、不回退到last。测试参数从训练配置恢复，Polyp按已有标准数据目录和独立输出位置执行。冒烟模式不能进入正式测试队列。测试阶段仍复用现有start_test入口、Conda/CUDA预检、nohup、独立PID/log和真实wait。队列状态记录TRAIN_STARTED/TRAIN_EXIT/TEST_STARTED/TEST_EXIT及整个seed状态，训练失败不测试；测试失败按CONTINUE_ON_ERROR处理。单次启动没有固定sleep；启动前同步预检仍需实际耗时。

重复种子示例：`bash sh/run_seed_queue.sh synapse 2222 2222 3407 2222`；也支持 `QUEUE_MODE=train-test` 和 `QUEUE_MODE=test`。不去重、不改种子值、不继承前一次训练权重。相同种子重复运行属于同种子复测，并非不同随机种子统计。

## 实验溯源与启动参数记录
启动器向终端与独立logs日志同时输出实际COMMAND、环境路径、GPU及队列标识；Python训练入口打印并在权重同目录独占写入完整config.json（原顶层参数不变，新增_provenance）；其中包含实际解析参数、代码提交/分支/已跟踪修改状态、时间、PID、主机、解释器、PyTorch/CUDA/cuDNN与常用依赖版本、GPU信息、启动日志/PID绝对路径、实际预训练权重和可选初始化checkpoint的路径/大小/SHA256、数据根和实际使用的列表SHA256及样本数。只读取文件，不修改数据，不记录完整环境或凭据。model_runtime.json在模型、优化器、loader构建后记录实际参数量、可训练参数量、优化器默认值及参数组、实际loader参数和样本数；不额外前向、不统计FLOPs、不改变随机序列。独立测试在自己的结果目录写test_config.json并记录checkpoint与训练config身份；Polyp在具体数据集子目录写入。启动在配置写入前失败时仍以Shell日志为准。历史权重不会被回填推测信息。Git状态只覆盖已跟踪文件，数据列表哈希不等于整个数据集内容哈希；预训练及测试权重哈希会带来一次顺序读取开销。直接Python运行同样记录config但无Shell日志/PID路径。

## 实际文件加载成功/失败日志
每次训练/独立测试中，预训练权重、完整分割权重、checkpoint配置校验、Synapse/ACDC划分清单和实际NPZ/H5样本、Polyp图像/掩膜及配对尺寸检查输出[FILE_LOAD_SUCCESS]或[FILE_LOAD_FAILED]。预训练或分割权重的成功事件必须在实际应用模型参数成功后才输出；config.json中的路径、exists、哈希只是文件身份，不是模型加载成功的证明。NPZ/H5成功表示image/img与label数组已经读取；后续数据有效性检查、增强、模型推理仍可能失败。Polyp的header、hash与真正RGB/L解码是不同阶段，不混为一谈。重复成功按本次独立实验、类型和文件/数据源去重（训练/验证/测试根目录分开）；数据样本只报首次成功及样例文件名/shape/dtype，不声称整个数据集都已读成功。失败保留真实路径、异常类型和原因，并原样抛出，不跳过坏样本。
所有事件输出到标准输出，由现有nohup日志持久化；成功创建实验目录并开始record后，同时写入同目录file_loads.jsonl。此前已产生的事件补存；如果在实验目录创建之前就失败，则以独立Shell日志为准。隐藏目录.file_load_seen只用于跨DataLoader进程/epoch去重，不是数据缓存，不影响读取、训练或评价。不同运行即使使用相同seed也独立记录。可用以下命令查看（把路径替换为真实实验目录）：
```bash
grep 'FILE_LOAD_' logs/<RUN_ID>.log
cat model_pth/<实际实验目录>/file_loads.jsonl
```
本次覆盖正式训练和独立测试的数据/权重读取入口，不要求所有离线数据预处理、安装或第三方库内部文件读取逐一打点。


## 2026-12-04 更新：权重筛选与末轮权重
以下新增规则覆盖本文前面的旧Top-N、空掩膜和安装说明；仅CASCADE分支，不改变EMCAD。

- `SAVE_LAST=1` 默认保存最终轮次的 `last.pth`，0禁用；它是额外独立权重，不计入Top-N数量。原作者三类入口都保存最终轮次（Polyp原本每轮覆盖last）；当前按用户要求规范文件名。Top-N开启保留最多N个候选，另可有last；关闭仅保存best及可选last。ACDC/Polyp没有Top-N。
- 文件名固定两位小数，例如 `epoch_210_dice_84.23_hd95_18.45.pth`，实际排序使用未舍入浮点数据，manifest记录rank_dice、mean_train_loss（仅日志）与实际选择划分。
- 恢复作者utils/utils.py的空GT特殊口径：预测非空且GT空为Dice=1、HD95=0；预测为空（含两者皆空）为Dice=0、HD95=0。与通用医学评价定义不同，不可将此口径与其他模型的标准定义直接混合比较。历史结果不重算。

```bash
# 安装独立环境：自动识别Conda base，也可显式设置两个路径
bash sh/install_cascade.sh
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/cascade_custom bash sh/install_cascade.sh
# 只启动有限步数冒烟（实际CUDA及真实数据需在服务器验证）
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 MAX_VALID_CASES=1 BATCH_SIZE=2 bash sh/start_train_synapse.sh
# 用冒烟权重测试严格加载和导出；输出隔离，不能作为论文指标
SMOKE_TEST=1 MAX_TEST_CASES=1 SAVE_PNG=1 CHECKPOINT=/actual/smoke/run/last.pth bash sh/start_test_synapse.sh
# 待真实验收后使用以下正式入口
```


## 当前生效：仅Dice筛选与论文7数据集支持
已经删除此前Loss筛选开关、Python参数和榜单排名逻辑。训练Loss计算、反向传播和日志保留。Synapse仅Dice Top-N，ACDC及内部Polyp仅验证Dice best。SAVE_LAST独立保留。

```bash
# 单数据集内部实验（原有EMCAD风格，需实际存在相同独立划分）
DATASET_NAME=ColonDB bash sh/start_train_polyp.sh
DATASET_NAME=ColonDB CHECKPOINT=/actual/run/PolypPVT-CASCADE.pth bash sh/start_test_polyp.sh
# 两种多器官模型按作者超参数运行；先做GPU真实数据验收
MODEL_VARIANT=PVT-CASCADE SYNAPSE_TOPK_SIZE=5 bash sh/start_train_synapse.sh
MODEL_VARIANT=TransCASCADE SYNAPSE_TOPK_SIZE=5 bash sh/start_train_synapse.sh
MODEL_VARIANT=PVT-CASCADE bash sh/start_train_acdc.sh
MODEL_VARIANT=TransCASCADE bash sh/start_train_acdc.sh
# 论文息肉联合训练，预先固定第100轮权重，不用任何测试集选best
POLYP_PROTOCOL=paper SAVE_LAST=1 bash sh/start_train_polyp.sh
# 统一权重测试全部5个数据集
POLYP_PROTOCOL=paper CHECKPOINT=/actual/run/last.pth bash sh/start_test_polyp.sh
# 单独测试某个论文数据集；可用Kvasir、ClinicDB、ColonDB、EndoScene、ETIS
POLYP_PROTOCOL=paper DATASET_NAME=ETIS CHECKPOINT=/actual/run/last.pth bash sh/start_test_polyp.sh
# 可选：从原1448张训练池预先划出独立验证集，按验证Dice筛选，不等同于完整训练池设置
POLYP_PROTOCOL=paper PAPER_TRAIN_PATH=/actual/train PAPER_VAL_PATH=/actual/val bash sh/start_train_polyp.sh
# 此时测试使用PolypPVT-CASCADE.pth
# 5次独立运行，训练后自动逐次用预定权重测试全部5个benchmark
POLYP_PROTOCOL=paper QUEUE_MODE=train-test bash sh/run_seed_queue.sh polyp 2222 3407 5678 1234 2026
```

默认共享目录：项目根上四级data/polyp/TrainDataset/{images,masks}，TestDataset/{Kvasir,CVC-ClinicDB,CVC-ColonDB,CVC-300,ETIS-LaribPolypDB}/{images,masks}。可用PAPER_POLYP_ROOT显式覆盖。原作者README提供预处理包：https://drive.google.com/file/d/1pFxb9NbM8mj_rlSawTlcXG1OdVGAbRQC/view 。不使用内部target目录替代官方划分。论文训练池1448张，测试总计800张（100/64/380/60/196）；论文文字中的900和548顺序与数据总量不一致，以原始文件清单为准。代码检查数量、配对和精确图像SHA256重叠，无法保证视频级去重或证明官方文件身份。原作者训练代码实际用五个测试集软Dice选择best；为避免测试选择偏差，本分支paper模式默认固定末轮，提供独立val时按Dice选择best，不能宣称完全等同作者选择策略。原作者训练/测试的四头损失与输出聚合、352输入、16 batch、100 epoch、1e-4 AdamW、多尺度及测试阈值不变。测试输出逐样本CSV及五数据集summary.csv。作者表3为PVT-CASCADE五次平均，不报告TransCASCADE息肉指标。尚未在真实GPU数据执行，不承诺达到论文数值。

### 数据数量差异说明（覆盖上文仅1448的限制）
WACV2023论文写548/64（推断ClinicDB）及900/100；PraNet官方README和同作者WACV2024 G-CASCADE补充材料则为550/62及900/100。已支持且只允许这两组联动计数：1448/800或1450/798，实际训练池及每个测试集数量写入config.json的paper_counts，独立测试严格复用记录计数。必须先以作者下载包的真实文件为准，不得自行搬动2张图来凑数，也不能把其他任意划分称为作者原划分。来源：https://github.com/DengPingFan/PraNet/blob/master/README.md ；https://openaccess.thecvf.com/content/WACV2024/supplemental/Rahman_G-CASCADE_Efficient_Cascaded_WACV_2024_supplemental.pdf 。
