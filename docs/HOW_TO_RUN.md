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
ColonDB、ACDC暂未提供有限步数冒烟选项，不能视为已经验证；独立验证在训练内部执行。完整恢复优化器断点、跨模型效果图、统一评价、显存测量仍未实现。Synapse冒烟权重不可用于正式结果。脚本前台执行，终端和logs同时记录；需要后台时可自行使用nohup并检查退出状态。不要在缺失验证集、权重、环境或未验收时执行完整训练。完整checkpoint测试要求同目录config.json。

模型合成数据检查（独立于训练，不读取真实数据，不保存正式权重）：
```bash
python -m tools.preflight --task synapse --batch 24 --device cuda --complexity
python -m tools.preflight --task polyp --batch 16 --device cuda
python -m tools.preflight --task acdc --batch 12 --device cuda
```
以上仅覆盖PVT-CASCADE变体；ACDC默认TransCASCADE不能据此判为通过。显存不足应明确调整配置并重新测量，不要自动改batch。--synthetic-no-pretrain 仅用于合成调试，不得用于正式复现。测试脚本已阻止 Synapse 冒烟权重进入正式测试。
