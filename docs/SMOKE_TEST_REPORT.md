# 当前阶段验收报告（未达到正式训练标准）
基线：d3f050ad6337ef1d8213367eefb5e141bcf2ce75。EMCAD只读参考：49ad12e699e2b0366a2be9d3d490ed4f9c1f3885。
当前执行环境无用户数据、预训练权重和 CUDA；容器 git ls-remote 因 DNS 失败；本地 PyTorch 2.10.0+cpu，CUDA 不可用。使用 GitHub API 获取和修改源文件，不等同于执行模型。
|检查|Synapse|ColonDB|ACDC|
|---|---|---|---|
|源码定向审查|部分完成|部分完成|部分完成|
|Python/Shell语法|NOT RUN|NOT RUN|NOT RUN|
|模型前向/反向|NOT RUN|NOT RUN|NOT RUN|
|真实数据/权重|BLOCKED|BLOCKED|BLOCKED|
|短训练/验证/重载/测试|NOT RUN|NOT RUN|NOT RUN|
|显存、图片、统一评价|NOT RUN|NOT RUN|NOT RUN|
不允许将本次提交直接认定为正式实验验收通过。Synapse 当前恢复原始18/12协议，不再要求valid_vol.txt或独立验证H5。不能修改原始共享列表而不保留版本。

历史版本验证（不代表当前18/12检查已测试）：在CPU容器中手工复制GitHub返回的 lib/synapse_splits.py 源码，执行临时目录三组模拟文件清单检查：
- PASS：互斥病例列表通过。
- PASS：验证列表与训练病例交叉时抛出 ValueError（Patient leakage）。
- PASS：缺失H5时抛出 FileNotFoundError。
这些只是文件清单/路径逻辑单元检查，临时文件为占位文件，未测试H5内容、PyTorch数据加载或模型。
新增 tools/preflight.py 尚未运行；需要在实际GPU环境执行。八个Shell与所有Python源码整体语法检查尚未实际执行。

## Top-N补充验证
核心提交6e5436c。CPU容器中复制三个辅助模块并逐个核对Git blob SHA，运行300轮纯榜单模拟、门槛/并列/命名/淘汰、带Conv/BN/Dropout小网络只读推理、参数/梯度/缓冲区逐值相等、故意修改参数与缓冲区触发保护、指标聚合和NaN计数，均通过。模拟权重为临时占位文件；未执行真实CASCADE模型、真实12病例、GPU或全仓语法检查。新增tests/test_synapse_topn.py提供复测入口，不能据此宣称真实训练验收通过。

## 多种子调度补充验收
Linux容器通过GitHub读取新脚本并手工复制：run_seed_queue.sh的Git blob SHA校验与提交一致（3216e77df90713227ee8a0e88af32fe6e55cc5cb），launch.sh及三个训练wrapper复制其非空非注释代码行。执行bash -n与模拟Python进程集成测试：三seed严格START/END串行、失败即停、继续策略及最终非零退出、ACDC/Polyp不传Top-N、边界seed与非法/重复seed、CUDA预检失败、TERM停止当前任务且不启动后续seed、单次启动保持后台，全部通过。新增tests/test_seed_queue.py为同类可复测测试（本容器执行的是手工探针，不是此新增文件本身）。未克隆完整仓库（DNS限制），未运行真实模型、数据、GPU或真实Conda环境。

## 调度统一复查（本次）
核心提交4b1a60b。Linux容器基于上轮复制的Shell执行代码重新应用本次修改，bash -n通过；tools/seed_queue_test.py手工复制后Git blob SHA与远程一致（f4ed4f80c7dcdbae1ddabfe4d146cd1dc9d60bd6），py_compile通过。模拟训练生成占位权重、config.json和Synapse manifest：Synapse/ACDC/Polyp两seed训练→测试严格串行、训练失败跳过测试、测试失败停止后续seed均通过；整组探针后段超时被终止，随后单独重测同卡锁拒绝（73）、异卡队列并行完成、显式权重纯测试、单次训练/测试立即返回均通过。未运行真实训练、真实权重加载、数据或GPU；测试脚本扩充用例用于服务器回归，未在此环境执行整份新测试文件。日志隔离Python修改为源码核查。互斥范围同一Linux用户、服务器、CASCADE队列和物理GPU编号，不约束独立手工任务。

## 启动参数/权重溯源验证
核心提交89f7886。Linux CPU容器手工复制lib/experiment_paths.py，Git blob SHA完全匹配远程10e770eadef5458f922f9905d20e804b23e198ac（10057字节），py_compile通过。用临时目录、合成Linear网络、AdamW、DataLoader和占位权重进行检查：原顶层seed/Top-N参数保留、旧check_checkpoint兼容、预训练和测试权重SHA256、训练配置SHA256、列表样本数、日志路径、模型参数量、优化器初始学习率和loader批次数、CPU torch RNG前后相等、独占写入防覆盖、RUN_CONFIG/TEST_CONFIG/MODEL_RUNTIME输出，全部通过。仅辅助模块CPU合成验收；未执行完整模型、真实训练/测试、GPU环境、全部Shell或整仓语法检查。

## 文件加载审计辅助模块验收
提交ad2a32e，Linux容器复制lib/file_load_audit.py并核对Git blob SHA=c471575061a5ea1e7c13214befbf07b514494fe0，py_compile通过。实际运行合成探针：早期事件补存、同一split重复成功去重、8个独立子进程各100次同类事件最终仅1条成功、重复失败各自记录并重抛、模拟权重应用失败不产生成功事件，全部通过。新增tests/test_file_load_audit.py用于回归；此次执行的是等效合成探针，不是完整新增测试文件或真实模型/真实数据/GPU验收。未验证网络共享文件系统下的多进程行为。


## 2026-12-04 后续：Dice-only及论文Polyp协议
在CPU容器中手工复制远程辅助模块，git hash-object与远程blob一致：utils/synapse_candidate_selection.py=1f18e5bd232124a80140df66bd63602cdc818bd9；lib/polyp_protocol.py=f4bde08ad9ffd13185f1c56d356ba7b7c0f03964；tests/test_polyp_protocol.py=f5e57cf3baba66b009abeb5254ba8850228db7a9（远程测试文件blob=f5e57cf3baba66b009abeb5254ba8850228db7a9）。两模块py_compile通过。300轮Dice Top-1/5/10逐轮对照理论榜单通过；两位小数命名、门槛、NaN拒绝通过。实际运行python -m unittest discover -s tests -p test_polyp_protocol.py -v，2项测试通过（含1448/64与1450/62两个子测试、错配数量、缺失mask、精确图像重叠、名称别名）。用占位字节文件，不是实际图像，不能证明真实解码或GPU训练。整仓git clone受DNS限制；未执行完整训练入口、Shell集成、模型前反向、真实数据/预训练权重、实际指标、显存或五数据集真实测试。不得据此宣布正式验收。

## 同卡队列并发策略更新
此前同卡锁拒绝73的历史测试已不再代表当前行为。新版回归测试要求同GPU相同seed的两个队列重叠运行、独立日志及权重，取消其中一个队列不影响另一个队列；队列内部仍串行。真实GPU并发需在服务器验收。
