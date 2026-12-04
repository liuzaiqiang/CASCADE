# 数据适配
以 EMCAD commit 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885 的 lib/project_paths.py、lib/pretrained_paths.py、sh/start_train_synapse.sh、sh/start_train_polyp.sh 为路径参考。
Synapse 共享9类标签：0背景，1 aorta，2 gallbladder，3 left kidney，4 right kidney，5 liver，6 pancreas，7 spleen，8 stomach。删除原14类重新映射的活动代码，保留注释；若使用原作者14类原始数据，必须另行定义协议。训练NPZ、验证/测试H5均用上下文管理器读取。病例ID通过正则提取，train与test_vol必须互斥且分别为18和12个病例；不再要求独立valid_vol。原作者每轮使用12病例选择best，最终报告须说明非盲测。没有实际数据可核验标签语义、患者、尺寸或哈希。ACDC读取既有train/valid/test列表，患者级泄漏未核实。Polyp默认作者联合训练与五测试集选best；显式internal才读取EMCAD风格train/val/test，不等价于作者外部泛化实验；视频序列泄漏及重复哈希待核实。原作者RGB归一化、软标签插值与逐图Min-Max保留，统一指标口径仍需处理。


## 论文联合息肉协议（paper）
读取原作者共享cascade_polyp_TrainDataset和五个cascade_polyp_TestDataset子目录；internal仍读取cascade_polyp_target/<dataset>/train、val、test。预检1448训练池、800测试图像（100/64/380/60/196）及图像mask stem配对、跨划分精确SHA256交叉；支持jpeg/jpg/png/tif/tiff大小写后缀，拒绝重名、缺失和错配。仅按原作者数据包实际文件布局，不生成训练划分、不复制共享资源。paper使用完整训练池，按原作者五测试集Soft Dice加权选择best，不设置独立val；不是独立盲测。未访问服务器真实文件，不声称真实样本数、视频级泄漏、预训练或模型指标已验证。

补充：兼容PraNet官方及同作者后续G-CASCADE说明的1450训练池/798测试（ClinicDB 62，其余不变），或CASCADE 2023正文的1448/800（ClinicDB 64）。检查训练总数与ClinicDB测试数量联动；不做随机划分，不调整任何样本，真实文件数量保存在paper_counts。

CASCADE 内部划分专用默认根为 `data/polyp/cascade_polyp_target`（项目上四级）；paper 默认读取 CASCADE 专用的 `cascade_polyp_TrainDataset` / `cascade_polyp_TestDataset`；原始作者数据包解压后仅重命名这两个目录，内部划分不变。
