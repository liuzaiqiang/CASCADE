# 数据适配
以 EMCAD commit 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885 的 lib/project_paths.py、lib/pretrained_paths.py、sh/start_train_synapse.sh、sh/start_train_polyp.sh 为路径参考。
Synapse 共享9类标签：0背景，1 aorta，2 gallbladder，3 left kidney，4 right kidney，5 liver，6 pancreas，7 spleen，8 stomach。删除原14类重新映射的活动代码，保留注释；若使用原作者14类原始数据，必须另行定义协议。训练NPZ、验证/测试H5均用上下文管理器读取。病例ID通过正则提取，train与test_vol必须互斥且分别为18和12个病例；不再要求独立valid_vol。原作者每轮使用12病例选择best，最终报告须说明非盲测。没有实际数据可核验标签语义、患者、尺寸或哈希。ACDC读取既有train/valid/test列表，患者级泄漏未核实。Polyp默认与EMCAD同目录train/val/test，不等价于作者外部泛化实验；视频序列泄漏及重复哈希待核实。原作者RGB归一化、软标签插值与逐图Min-Max保留，统一指标口径仍需处理。
