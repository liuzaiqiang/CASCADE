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
不允许将本次提交直接认定为正式实验验收通过。Synapse 必须先准备共享病例级 valid_vol.txt 和对应 H5，且 train.txt 删除同一患者的全部训练切片。不能修改原始共享列表而不保留版本。

后续验证：在当前CPU容器中手工复制GitHub返回的 lib/synapse_splits.py 源码，执行临时目录三组模拟文件清单检查：
- PASS：互斥病例列表通过。
- PASS：验证列表与训练病例交叉时抛出 ValueError（Patient leakage）。
- PASS：缺失H5时抛出 FileNotFoundError。
这些只是文件清单/路径逻辑单元检查，临时文件为占位文件，未测试H5内容、PyTorch数据加载或模型。
新增 tools/preflight.py 尚未运行；需要在实际GPU环境执行。七个Shell与所有Python源码整体语法检查尚未实际执行。
