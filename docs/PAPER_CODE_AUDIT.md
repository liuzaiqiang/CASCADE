# CASCADE 论文与代码定向审计（部分完成）
正式论文：Md Mostafijur Rahman, Radu Marculescu, Medical Image Segmentation via Cascaded Attention Decoding, WACV 2023, 6222–6231，https://openaccess.thecvf.com/content/WACV2023/html/Rahman_Medical_Image_Segmentation_via_Cascaded_Attention_Decoding_WACV_2023_paper.html 。官方 https://github.com/SLDGroup/CASCADE 。起始commit d3f050ad6337ef1d8213367eefb5e141bcf2ce75。
|检查|原始实现|处理|等级|
|---|---|---|---|
|Synapse模型|train_synapse.py默认TransCASCADE|显式变体，PVT作为本任务默认|P1|
|Synapse划分|trainer.py每轮test_vol|恢复作者18/12协议、train/test病例互斥；记录test_vol用于选权重|协议差异|
|标签|dataset_synapse.py删除5、11映射5|公共9类不转换|P0|
|训练状态|trainer.py验证后下一轮无train()|每轮恢复train|P0|
|空掩膜|utils/utils.py空GT非空预测Dice=1|改0，未定义距离NaN|P0|
|Polyp选择|train_polyp.py按5个测试集选best|独立val|P0|
|ACDC测试|train_ACDC.py每次best测试|删除训练中测试|P0|
|路径/关闭资源|相对原作者路径，未关闭NPZ/H5|上四级、上下文管理|P2|
|输出|四头相加，不能替换成最后一头|保留|一致|
|PVT预训练|按存在键加载|记录匹配率并拒绝未预期不匹配|P1|
|复杂度|utils/utils.py CalParams|保留作者实现，未运行|待验收|
本轮未完成补充材料查验、完整论文逐页比对、所有核心算子逐行检查、官方仓库逐文件diff。源码修补不能视作真实训练通过。
