# CASCADE 启动说明（未通过正式训练验收）
先激活独立环境，原作者推荐 Python 3.8 / PyTorch 1.11 / torchvision 0.12。根据GPU驱动选择官方CUDA构建，不要覆盖可用EMCAD环境。依赖见 requirements.txt。当前提交未执行真实数据及GPU测试。
```bash
git fetch origin
git switch codex_fix_1
git pull --ff-only origin codex_fix_1
python -m compileall -q lib utils train_synapse.py test_synapse.py train_ACDC.py test_ACDC.py train_polyp.py test_polyp.py trainer.py
for f in sh/*.sh; do bash -n "$f" || exit; done
```
默认公共路径相对于项目根上四级：data/Synapse、data/ACDC、data/polyp/cascade_polyp_target/ColonDB、pretrained_pth/pvt/pvt_v2_b2.pth。ViT在pretrained_pth/vit/imagenet21k。可通过 DATA_ROOT、PRETRAINED_ROOT、PRETRAINED_WEIGHT 显式覆盖。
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
默认后台安装，保留独立安装日志、PID、最终退出码、pip-freeze与conda-explicit。原作者明确要求Python 3.8、PyTorch 1.11.0、torchvision 0.12.0，requirements指定cu113。其他版本为兼容性选型：NumPy 1.24.4、SciPy 1.10.1、MedPy 0.5.2、SimpleITK 2.3.1由conda-forge共同求解，随后安装原版CUDA wheel和固定pip依赖。默认不修改已有环境，仅验收；仅CASCADE_REPAIR=1且有安装器标记时允许修复，不修改base或EMCAD。可用CONDA_BASE、CONDA_CHANNEL、PIP_INDEX、TORCH_INDEX、MMCV_WHEELS覆盖下载配置。Python 3.8已经停止官方维护，本环境仅供历史模型复现。

## Synapse在线Top-N与只读评价
参考EMCAD 49ad12e 的trainer.py、utils/synapse_candidate_selection.py。仅Synapse启用，ACDC、Polyp各自使用独立Top-N榜单。每轮训练后完整12例Dice，符合门槛且能入榜才重新完整12例计算Dice/HD95/IoU/ASSD。排序只看基础Dice，平分不挤掉已满榜单的旧候选。默认开启、N=6、阈值0%（不套用EMCAD的84.10%）。开启时仅保存Top-N文件；关闭时仅严格刷新best.pth，不再额外保存周期权重，与参考模式一致。历史CSV/JSONL保留已淘汰候选；manifest是当前榜单。HD95以网格单位记录，空表面未定义距离为nan，JSON为null，不伪造0。冒烟模式关闭Top-N。所有评价通过eval/no_grad与参数版本、梯度、buffer检查；未使用optimizer、未反向、未重载权重。评价集参与选权重，不是独立盲测。
```bash
SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=6 SYNAPSE_TOPK_DICE_THRESHOLD=0.0 bash sh/start_train_synapse.sh
SYNAPSE_TOPK_ENABLED=0 bash sh/start_train_synapse.sh
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/cascade bash sh/start_train_synapse.sh
# 已激活正确环境且希望跳过脚本激活时，两项必须显式设空：
CONDA_BASE= CONDA_ENV_PREFIX= bash sh/start_train_synapse.sh
```
六个训练/测试入口与安装脚本共享动态Conda定位逻辑；外部变量可覆盖，显式双空使用当前已激活环境。

## 同模型多种子连续训练
参考EMCAD sh/run_seed_queue.sh；CASCADE现有wrapper使用exec，不能source后直接wait，因此新增内部CASCADE_QUEUE_WAIT模式，默认单次启动行为不变。队列复用对应start_train脚本，仅逐次设置SEED，等待实际Python退出才启动下一个seed。整条队列默认nohup后台运行；默认QUEUE_MODE=train仅训练；可选train-test依次训练与独立测试，或test执行显式权重的测试队列；不按测试指标挑选种子。Synapse Top-N保持原样；ACDC、Polyp均仅保留当前榜单权重及历史指标。

```bash
bash sh/run_seed_queue.sh synapse 2222 3407 5678
bash sh/run_seed_queue.sh acdc 2222 3407 5678
DATASET_NAME=ColonDB bash sh/run_seed_queue.sh polyp 2222 3407 5678
CUDA_DEVICE=1 MODEL_VARIANT=PVT-CASCADE bash sh/run_seed_queue.sh acdc 2222 3407
CONTINUE_ON_ERROR=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/cascade bash sh/run_seed_queue.sh synapse 2222 3407
```
所有种子必须是0..4294967295的非负十进制整数（不带前导零），队列内允许重复，同一seed每出现一次就执行一个独立任务。每个任务实际启动时获取服务器秒级时间戳YYYYMMDD_HHMMSS，日志定位文件和Polyp测试输出使用该时间戳；状态表保留queue_item序号用于追踪。仅同seed同秒产生路径冲突时追加任务序号，不等待、不限制重复种子。训练权重和单次日志仍沿用已有独立时间戳。纯测试模式重复同一seed时使用映射中该seed的同一权重，分别测试并保存独立结果。队列参数仅接受数据集类型和种子列表；其他配置使用已有环境变量或修改所选启动器，避免附加--seed覆盖实际队列种子。默认首个失败即停止，CONTINUE_ON_ERROR=1继续其余seed但最终返回非零状态。logs/seed_queue_*.log、.pid、.status.tsv、.exit_code记录队列状态；单次日志仍独立，队列内已实际启动的Python进程正常退出或报错退出后还生成对应.exit_code；启动前预检失败或强制终止时以队列状态和日志为准。模型目录沿用已有seed层与时间戳，互不覆盖。终止队列使用启动时打印的QUEUE_PID（先核对PID身份），kill -TERM PID会通知当前训练进程组并停止后续种子；SIGKILL无法触发清理或写最终退出码。取消同一Linux用户同一物理GPU的队列互斥；同卡可以并发启动多个CASCADE队列（包括同模型、同数据集、同seed或项目副本）。每个队列内部仍串行，队列间独立日志、权重、PID与停止信号。显存及GPU资源由用户自行安排。真实训练和服务器环境仍须单独验收。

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
`train-test` 根据当前训练日志中的 `RUN_OUTPUT` 和 `config.json` 定位权重。Synapse 使用现存 Top-N 第一名或训练摘要中的最佳权重，ACDC 使用 `best.pth`，Polyp 使用对应变体的 `PolypPVT-CASCADE.pth` 或 `PolypTransCASCADE.pth`。缺少最佳权重时该项退出并报告错误。队列测试沿用单次测试入口的配置恢复和数据预检。队列会等待测试退出后再启动下一颗种子。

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

- `SAVE_LAST=1` 默认保存最终轮次的 `last.pth`，0禁用；它是额外独立权重，不计入Top-N数量。原作者三类入口都保存最终轮次（Polyp原本每轮覆盖last）；当前按用户要求规范文件名。Top-N开启保留最多N个候选，另可有last；ACDC和Polyp另独立维护全局best。ACDC关闭Top-N时仅保存best及可选last；Polyp关闭时恢复作者历史best保存。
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


## 当前生效：严格复现作者的默认协议（覆盖此前历史说明）
- Synapse、ACDC默认TransCASCADE，显式MODEL_VARIANT=PVT-CASCADE可复现论文另一变体；224输入，batch 24/12，150轮，AdamW 1e-4。
- Synapse原18/12协议，关闭Top-N时按作者Dice >= best覆盖best.pth；用户指定的Top-N仍默认开启、只按Dice排名。ACDC从首个有效验证Dice开始保存best.pth，之后仅严格刷新历史最高值；0.8只记录是否超过原作者参考门槛。
- Polyp默认paper，使用官方cascade_polyp_TrainDataset全量联合训练，不划独立val；每轮按作者顺序在5个cascade_polyp_TestDataset计算逐图Soft Dice（四位小数），按图像数加权，严格超过历史best（初值0）保存PolypPVT-CASCADE.pth；关闭Top-N时另保存原作者当轮历史best。训练后统一用该best测试5个数据集，计算Hard Dice/IoU。不得将此结果称为独立盲测。
- 仍可显式POLYP_PROTOCOL=internal进行非论文单数据集独立对照；不得混报两种协议。旧paper固定末轮或独立val的权重不得用于当前作者协议测试，需重训。
- Loss仅用于训练与日志，不用于选择权重。SAVE_LAST保留用户要求的末轮独立权重；不替代Best。
- 公共data和pretrained_pth默认从项目根上四级读取，训练/测试日志、权重目录和队列机制保留。

```bash
# 默认作者模型/协议
bash sh/start_train_synapse.sh
bash sh/start_train_acdc.sh
bash sh/start_train_polyp.sh
CHECKPOINT=/actual/run/PolypPVT-CASCADE.pth bash sh/start_test_polyp.sh
QUEUE_MODE=train-test bash sh/run_seed_queue.sh polyp 2222 3407 5678 1234 2026
# 显式PVT变体
MODEL_VARIANT=PVT-CASCADE bash sh/start_train_synapse.sh
MODEL_VARIANT=PVT-CASCADE bash sh/start_train_acdc.sh
# 非论文单数据集对照（显式）
POLYP_PROTOCOL=internal DATASET_NAME=ColonDB bash sh/start_train_polyp.sh
POLYP_PROTOCOL=internal DATASET_NAME=ColonDB CHECKPOINT=/actual/run/PolypPVT-CASCADE.pth bash sh/start_test_polyp.sh
```

Polyp作者预处理包：https://drive.google.com/file/d/1pFxb9NbM8mj_rlSawTlcXG1OdVGAbRQC/view 。默认data/polyp/cascade_polyp_TrainDataset与cascade_polyp_TestDataset/{CVC-300,CVC-ClinicDB,Kvasir,CVC-ColonDB,ETIS-LaribPolypDB}，每个均含images/masks；PAPER_POLYP_ROOT可覆盖根目录。两种已公开计数1448/800（ClinicDB 64）或1450/798（ClinicDB 62）均可，必须使用作者数据包实际划分，不自行凑数。训练计数写入config.json，五集最终测试复用。同一作者后续G-CASCADE补充材料：https://openaccess.thecvf.com/content/WACV2024/supplemental/Rahman_G-CASCADE_Efficient_Cascaded_WACV_2024_supplemental.pdf 。原作者Soft Dice选权重涉及测试集复用，代码日志明确提示。真实GPU验收未运行。


### ColonDB 训练

`DATASET_NAME=ColonDB` 会选择 `internal`，读取 `POLYP_ROOT/ColonDB/{train,val,test}/{images,masks}`。`POLYP_ROOT` 默认是项目根上四级的 `data/polyp/cascade_polyp_target`。两个模型共用 RGB 输入、二值掩膜、四头结构损失和验证集 Soft Dice 选权重。独立测试读取 `test`。

```bash
DATASET_NAME=ColonDB MODEL_VARIANT=PVT-CASCADE bash sh/start_train_polyp.sh
DATASET_NAME=ColonDB MODEL_VARIANT=TransCASCADE bash sh/start_train_polyp.sh
```

PVT-CASCADE 使用 PVTv2-B2 `.pth` 预训练和原有的 `0.75 / 1.0 / 1.25` 三尺度训练。TransCASCADE 使用 `R50+ViT-B_16.npz` 预训练，训练、验证和测试均使用指定的 `IMG_SIZE`，以匹配构造时的位置编码网格。`PRETRAINED_WEIGHT` 可为两个变体分别指定预训练文件。默认输入边长均为 352。直接运行 Python 时可以用 `--model_variant`、`--dataset_name`、`--img_size`、`--batch_size`、`--max_epochs`、`--base_lr` 和 `--seed`。

省略数据集和协议时，Polyp 启动器继续使用作者的 `paper` 联合训练。用 `DATASET_NAME=ColonDB` 启动新实验时，`internal` 结果对应 ColonDB 内部分割对照实验。

### 多种子训练和单权重测试命令

在项目根目录运行。先设置服务器上的 Conda、数据和预训练目录。每条训练命令选定一个模型，依次完成列出的种子。把 `MODEL` 改为 `PVT-CASCADE` 即可运行另一变体。

```bash
export CONDA_BASE=/path/to/miniconda3
export CONDA_ENV_PREFIX="$CONDA_BASE/envs/cascade"
export DATA_ROOT=/path/to/data
export PRETRAINED_ROOT=/path/to/pretrained_pth
export CUDA_DEVICE=0
MODEL=TransCASCADE

MODEL_VARIANT="$MODEL" IMG_SIZE=224 BATCH_SIZE=24 MAX_EPOCHS=150 BASE_LR=0.0001 \
  NUM_WORKERS=8 SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=5 SYNAPSE_TOPK_DICE_THRESHOLD=80 \
  SAVE_LAST=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678

MODEL_VARIANT="$MODEL" IMG_SIZE=224 BATCH_SIZE=12 MAX_EPOCHS=150 BASE_LR=0.0001 \
  ACDC_TOPK_ENABLED=1 ACDC_TOPK_SIZE=6 ACDC_TOPK_DICE_THRESHOLD=90 \
  SAVE_LAST=1 bash sh/run_seed_queue.sh acdc 2222 3407 5678

MODEL_VARIANT="$MODEL" DATASET_NAME=ColonDB POLYP_PROTOCOL=internal \
  POLYP_ROOT="$DATA_ROOT/polyp/cascade_polyp_target" IMG_SIZE=352 BATCH_SIZE=16 \
  MAX_EPOCHS=100 BASE_LR=0.0001 NUM_WORKERS=4 POLYP_TOPK_ENABLED=1 \
  POLYP_TOPK_SIZE=6 POLYP_TOPK_DICE_THRESHOLD=0 SAVE_LAST=1 \
  bash sh/run_seed_queue.sh polyp 2222 3407 5678

MODEL_VARIANT="$MODEL" POLYP_PROTOCOL=paper PAPER_POLYP_ROOT="$DATA_ROOT/polyp" \
  IMG_SIZE=352 BATCH_SIZE=16 MAX_EPOCHS=100 BASE_LR=0.0001 NUM_WORKERS=4 \
  bash sh/run_seed_queue.sh polyp 2222 3407 5678
```

训练可另设 `PRETRAINED_WEIGHT`、`RUN_PURPOSE`、`QUEUE_MODE=train-test` 和 `CONTINUE_ON_ERROR=1`。有标准 `train/val/test` 划分的其他息肉数据集可替换第三条命令的 `DATASET_NAME`。已激活正确环境时，可对相应命令显式传入 `CONDA_BASE= CONDA_ENV_PREFIX=`。

单权重测试会从 `.pth` 同级的 `config.json` 恢复配置。下列 `IMG_SIZE`、`MODEL_VARIANT`、`SEED` 和数据协议的显式值需要与训练相符。`OUTPUT_DIR` 可指定一个尚不存在的同级结果目录名。`TEST_CHECK_ONLY=1` 可先检查命令、配置和数据路径。

```bash
CHECKPOINT=/path/to/synapse/run/epoch_150_dice_82.00_hd95_18.00.pth MODEL_VARIANT="$MODEL" \
  IMG_SIZE=224 SEED=2222 OUTPUT_DIR=test_manual SAVE_PNG=1 TEST_NUM_WORKERS=0 \
  bash sh/start_test_synapse.sh

CHECKPOINT=/path/to/acdc/run/best.pth MODEL_VARIANT="$MODEL" \
  IMG_SIZE=224 SEED=2222 OUTPUT_DIR=test_manual \
  bash sh/start_test_acdc.sh

CHECKPOINT="/path/to/colondb/run/Polyp${MODEL}.pth" MODEL_VARIANT="$MODEL" \
  IMG_SIZE=352 SEED=2222 POLYP_PROTOCOL=internal DATASET_NAME=ColonDB \
  POLYP_ROOT="$DATA_ROOT/polyp/cascade_polyp_target" OUTPUT_DIR=test_manual \
  bash sh/start_test_polyp.sh

CHECKPOINT="/path/to/paper/run/Polyp${MODEL}.pth" MODEL_VARIANT="$MODEL" \
  IMG_SIZE=352 SEED=2222 POLYP_PROTOCOL=paper DATASET_NAME=all \
  PAPER_POLYP_ROOT="$DATA_ROOT/polyp" OUTPUT_DIR=test_manual \
  bash sh/start_test_polyp.sh
```

测试还可通过 `VIT_NAME`、`N_SKIP`、`VIT_PATCHES_SIZE` 校验 TransCASCADE 参数。Synapse、ACDC 可显式校验 `VOLUME_PATH` 和 `LIST_DIR`，ACDC 也可校验 `ROOT_DIR` 和 `Z_SPACING`。作者 Polyp 协议的 `DATASET_NAME` 可设为 `ColonDB` 等单个测试集。

## Polyp Top-N与ACDC低于原作者门槛时的Best保存
- Polyp训练脚本顶部可配置 `POLYP_TOPK_ENABLED=1`、`POLYP_TOPK_SIZE=6`、`POLYP_TOPK_DICE_THRESHOLD=0.0`。门槛单位为百分数，达到门槛且榜单未满或严格超过末位才入榜；同分早轮优先。只按现有加权Soft Dice排名，Loss仅记录，不新增推理。
- 每次入榜在实验权重根保存 `epoch_XXX_dice_XX.XX.pth`，淘汰时从当前榜单移除并删除对应权重，仅保留当前至多N个候选。`polyp_topk_manifest.json`为当前榜单，`polyp_topk_history.jsonl`为所有入榜事件，`polyp_epoch_metrics.jsonl`记录每轮总体与各数据集Soft Dice、图像数、Loss和是否入榜。另保留全局best及可选last。
- 原作者全局 `PolypPVT-CASCADE.pth` 独立保存，即使Top-N门槛过高导致榜单为空。Top-N开启时不额外保存逐轮历史best副本；关闭时恢复原作者历史best保存逻辑。队列默认始终使用全局best；不得按Hard Dice重新选权重。显式诊断仍在榜单中的Top-N权重时可运行 `CHECKPOINT=/absolute/run/epoch_010_dice_85.00.pth bash sh/start_test_polyp.sh --allow_candidate_checkpoint`，结果不是原作者全局best的报告。
- ACDC首次有效验证即保存best，后续严格超过才覆盖；0.8仅日志参考，不阻止低于门槛的最优权重保存。仍不在训练中读取测试集，SAVE_LAST独立。

## ACDC独立Top-N与全局Best兜底
- `sh/start_train_acdc.sh` 顶部：`ACDC_TOPK_ENABLED=1`、`ACDC_TOPK_SIZE=6`、`ACDC_TOPK_DICE_THRESHOLD=80.0`。仅按原有验证集平均Dice排名，门槛为百分数，达到门槛且榜单未满或严格超过末位才入榜；同分早轮优先。
- 入榜保存 `epoch_XXX_dice_XX.XX.pth`；淘汰时从实时榜单移除并删除对应pth，历史入榜指标继续记录。`acdc_topk_manifest.json`、`acdc_topk_history.jsonl`、`acdc_epoch_metrics.jsonl` 分别记录当前榜单、所有入榜事件及每轮验证轨迹。
- 无论是否启用Top-N、是否达到门槛，均从首个有效验证结果开始维护全局 `best.pth`。全程低于门槛时榜单为空，仍有最高验证Dice的best.pth；SAVE_LAST独立。默认连续训练测试队列继续使用best.pth。未使用测试集选权重，不新增推理或改变网络/损失。

## CASCADE共享环境一键安装与验收
- `bash sh/install_cascade.sh` 默认后台；`bash sh/install_cascade.sh --foreground` 前台同步并保存日志。默认选物理GPU 0，`INSTALL_GPU=1` 可选另一张卡。空闲GPU上执行。
- 固定Python 3.8.20、torch 1.11.0+cu113、torchvision 0.12.0+cu113；MedPy 0.5.2使用conda-forge预编译包，与NumPy 1.24.4/SciPy 1.10.1/SimpleITK 2.3.1共同求解。mmcv-full 1.6.2仅使用匹配的二进制wheel。禁止将CASCADE依赖安装到base。
- 安装器成功标志要求pip check、语法检查、CPU Top-N单元测试、实际MedPy指标（含不同表面点数量的ASSD回归测试）/NumPy桥接、两种模型Synapse/ACDC与PVT息肉的合成GPU前向/反向/AdamW更新/评估全部通过。不读取真实数据或预训练权重，不等同真实训练验收。
- 已有环境默认只验收，不静默覆盖。新安装成功创建Conda环境后写管理标记；如后续依赖安装失败，可 `CASCADE_REPAIR=1 bash sh/install_cascade.sh` 修复该受管环境，其他环境请选择新prefix。不会自动删除已有环境。默认conda-forge；网络、驱动、存储、显存或解析失败均保留日志和非零退出码。

## 国内镜像优先安装
默认 Conda 使用南京大学 conda-forge 完整 URL（中科大、清华备用），PyPI 使用清华源（阿里云、中科大备用），PyTorch cu113 优先上海交大、失败后南京大学。镜像是否保留旧 wheel 由服务器实际下载验证，严格锁版本，不降级到CPU或其它CUDA。默认不尝试国外 PyTorch，显式 ALLOW_OFFICIAL_TORCH=1 可开启官方备用。MMCV 使用匹配 OpenMMLab wheel 索引，未确认通用国内镜像；可设置 WHEELHOUSE 为本地预下载 wheel 目录或 MMCV_WHEELS 为可用索引。CONDA_CHANNEL、PIP_INDEX、TORCH_INDEX、TORCH_FALLBACK_INDEX 均可覆盖，不修改全局 Conda/pip 配置。Conda 关闭 notices 拉取，保留 TLS 校验。后台安装日志记录镜像和失败阶段。

### Conda镜像访问重置/terms.json超时
安装进程固定 `CONDA_NO_PLUGINS=true` 与 `CONDA_SOLVER=classic`，只使用配置的社区conda-forge源，不使用defaults，不修改base或全局配置。先探测linux-64/noarch repodata，再实际尝试安装，失败尝试下一个镜像（不自动覆盖失败留下的未知目录）。可通过 `CONDA_CHANNEL`、空格分隔的 `CONDA_FALLBACK_CHANNELS`、`MIRROR_PROBE_TIMEOUT` 覆盖；pip同样支持 `PIP_FALLBACK_INDEXES`。探测通过不保证包下载/求解成功。全部镜像失败时检查服务器DNS/代理/防火墙或离线渠道。core版本与GPU验收不变。

### 大文件自动续装（当前规则）
同一个 `bash sh/install_cascade.sh --foreground` 自动恢复带安装器标记的环境；已安装的精确Conda基础依赖和Torch/MMCV跳过，未知环境仅验收。阿里云优先、上海交大备用，直接下载精确Linux cp38 CUDA11.3 wheel，国内源不跟随外站重定向；官方源仍需显式开启。按源保留`.part`断点，失败自动续传或切换，下载无进度超时，完整文件SHA256不符绝不安装；全部GPU验收成功后清理安装器缓存。普通PyPI和MMCV仍沿用既定版本与下载配置。若网络中断，再执行同一个脚本，无需手动下载或删除环境。`CASCADE_REPAIR=0`仅验收已有环境。此前关于默认仅验收受管环境及旧PyTorch镜像顺序的描述以本节为准。
