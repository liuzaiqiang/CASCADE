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
Synapse 必须先准备病例互斥的 train.txt、valid_vol.txt、test_vol.txt，以及 valid_vol_h5 对应病例体；不要修改共享正式划分而不记录版本。原始测试集不能当验证集。
```bash
SMOKE_TEST=1 bash sh/start_train_synapse.sh
# 仅当验收通过之后才执行：
bash sh/start_train_synapse.sh
# 验证集独立推理（路径替换为真实值）
CHECKPOINT=/actual/run/best.pth bash sh/start_test_synapse.sh --eval_split valid_vol --volume_path /actual/valid_vol_h5
# 最终测试：
CHECKPOINT=/actual/run/best.pth SAVE_PNG=1 bash sh/start_test_synapse.sh
DATASET_NAME=ColonDB bash sh/start_train_polyp.sh
DATASET_NAME=ColonDB CHECKPOINT=/actual/run/PolypPVT-CASCADE.pth bash sh/start_test_polyp.sh
bash sh/start_train_acdc.sh
CHECKPOINT=/actual/run/best.pth bash sh/start_test_acdc.sh
```
ColonDB、ACDC暂未提供有限步数冒烟选项，不能视为已经验证；独立验证在训练内部执行。完整恢复优化器断点、跨模型效果图、统一评价、显存测量仍未实现。Synapse冒烟权重不可用于正式结果。六个训练/测试入口均默认通过 nohup 后台运行，直接 bash 启动即可，不必额外添加 nohup 或 &。启动前同步检查 CUDA；通过后打印 RUN_ID、PID、PID_FILE、LOG_FILE。日志和 PID 文件集中存放于项目根 logs/。不要在缺失验证集、权重、环境或未验收时执行完整训练。完整checkpoint测试要求同目录config.json。

模型合成数据检查（独立于训练，不读取真实数据，不保存正式权重）：
```bash
python -m tools.preflight --task synapse --batch 24 --device cuda --complexity
python -m tools.preflight --task polyp --batch 16 --device cuda
python -m tools.preflight --task acdc --batch 12 --device cuda
```
以上仅覆盖PVT-CASCADE变体；ACDC默认TransCASCADE不能据此判为通过。显存不足应明确调整配置并重新测量，不要自动改batch。--synthetic-no-pretrain 仅用于合成调试，不得用于正式复现。测试脚本已阻止 Synapse 冒烟权重进入正式测试。

## 后台任务管理
启动器只负责提交后台任务，返回不代表训练成功。启动后若程序退出，查看日志中的异常；1秒内退出的错误会尽量由启动器报告退出码，后续异步退出没有单独的退出码文件。PID 文件保留历史记录，不能仅凭文件存在判断进程仍在运行。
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
