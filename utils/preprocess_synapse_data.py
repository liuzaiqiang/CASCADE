# 导入 os，使后续代码可以访问对应库的接口。
import os
# 从 pathlib 引入 Path，供本文件的preprocess_synapse_data.py逻辑调用。
from pathlib import Path
# 导入 sys，使后续代码可以访问对应库的接口。
import sys
# 支持直接运行脚本和 python -m utils.preprocess_synapse_data 两种方式。
# 检查条件 __package__ in (None, '')；仅条件成立时进入下方分支，否则继续检查后续分支。
if __package__ in (None, ''):
    # 调用 sys.path.insert，执行当前 preprocess_synapse_data.py 所需的操作；参数决定处理对象和行为。
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# 从 lib.project_paths 引入 SYNAPSE_ROOT，供本文件的preprocess_synapse_data.py逻辑调用。
from lib.project_paths import SYNAPSE_ROOT
# 导入 shutil，使后续代码可以访问对应库的接口。
import shutil
# 从 time 引入 time，供本文件的preprocess_synapse_data.py逻辑调用。
from time import time

# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 SimpleITK as sitk，使后续代码可以访问对应库的接口。
import SimpleITK as sitk
# 导入 nibabel as nib，使后续代码可以访问对应库的接口。
import nibabel as nib
# 导入 scipy.ndimage as ndimage，使后续代码可以访问对应库的接口。
import scipy.ndimage as ndimage
# 导入 h5py，使后续代码可以访问对应库的接口。
import h5py

# 设置splits（splits）：计算或取得 ['train', 'test']，供当前 preprocess_synapse_data.py 中的后续语句使用。
splits = ['train', 'test']
#train = True # Set True to process training set and set False for testset 

# 遍历 splits，每次将当前元素绑定给 split，然后执行循环体。
for split in splits:
    # 调用 if，执行当前 preprocess_synapse_data.py 所需的操作；参数决定处理对象和行为。
    if(split == 'train'):
        # 设置ct_path（ct_path）：计算或取得 str(SYNAPSE_ROOT / 'Abdomen/RawData/TrainSet/img') # set your path to your trainset directory，供当前 preprocess_synapse_data.py 中的后续语句使用。
        ct_path = str(SYNAPSE_ROOT / 'Abdomen/RawData/TrainSet/img') # set your path to your trainset directory
        # 设置seg_path（seg_path）：计算或取得 str(SYNAPSE_ROOT / 'Abdomen/RawData/TrainSet/label')，供当前 preprocess_synapse_data.py 中的后续语句使用。
        seg_path = str(SYNAPSE_ROOT / 'Abdomen/RawData/TrainSet/label') 
        # 设置输出保存目录（save_path）：计算或取得 str(SYNAPSE_ROOT / 'train_npz_new/')，供当前 preprocess_synapse_data.py 中的后续语句使用。
        save_path = str(SYNAPSE_ROOT / 'train_npz_new/')
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置ct_path（ct_path）：计算或取得 str(SYNAPSE_ROOT / 'Abdomen/RawData/TestSet/img') # set your path to your testset directory，供当前 preprocess_synapse_data.py 中的后续语句使用。
        ct_path = str(SYNAPSE_ROOT / 'Abdomen/RawData/TestSet/img') # set your path to your testset directory
        # 设置seg_path（seg_path）：计算或取得 str(SYNAPSE_ROOT / 'Abdomen/RawData/TestSet/label')，供当前 preprocess_synapse_data.py 中的后续语句使用。
        seg_path = str(SYNAPSE_ROOT / 'Abdomen/RawData/TestSet/label')
        # 设置输出保存目录（save_path）：计算或取得 str(SYNAPSE_ROOT / 'test_vol_h5_new/')，供当前 preprocess_synapse_data.py 中的后续语句使用。
        save_path = str(SYNAPSE_ROOT / 'test_vol_h5_new/')
    
    # 检查条件 os.path.exists(save_path) is False；仅条件成立时进入下方分支，否则继续检查后续分支。
    if os.path.exists(save_path) is False:
        # 调用 os.mkdir，执行当前 preprocess_synapse_data.py 所需的操作；参数决定处理对象和行为。
        os.mkdir(save_path)

    # 设置upper（upper）：计算或取得 275，供当前 preprocess_synapse_data.py 中的后续语句使用。
    upper = 275 
    # 设置lower（lower）：计算或取得 -125，供当前 preprocess_synapse_data.py 中的后续语句使用。
    lower = -125

    # 设置start_time（start_time）：计算或取得 time()，供当前 preprocess_synapse_data.py 中的后续语句使用。
    start_time = time()

    # 遍历 os.listdir(ct_path)，每次将当前元素绑定给 ct_file，然后执行循环体。
    for ct_file in os.listdir(ct_path):

        # 设置ct（ct）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        ct = nib.load(os.path.join(ct_path, ct_file))
        # 设置seg（seg）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        seg = nib.load(os.path.join(seg_path, ct_file.replace('img', 'label')))

        #Convert them to numpy format, 
        # 设置ct_array（ct_array）：计算或取得 ct.get_fdata()，供当前 preprocess_synapse_data.py 中的后续语句使用。
        ct_array = ct.get_fdata()
        # 设置seg_array（seg_array）：计算或取得 seg.get_fdata()，供当前 preprocess_synapse_data.py 中的后续语句使用。
        seg_array = seg.get_fdata()

        # 设置ct_array（ct_array）：计算或取得 np.clip(ct_array, lower, upper)，供当前 preprocess_synapse_data.py 中的后续语句使用。
        ct_array = np.clip(ct_array, lower, upper)
    
        #print([np.min(ct_array), np.max(ct_array)])
    
        #normalize each 3D image to [0, 1] 
        # 设置ct_array（ct_array）：计算或取得 (ct_array - lower) / (upper - lower)，供当前 preprocess_synapse_data.py 中的后续语句使用。
        ct_array = (ct_array - lower) / (upper - lower)
    
        #print([np.min(ct_array), np.max(ct_array)])
    
        # 设置ct_array（ct_array）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        ct_array = np.transpose(ct_array, (2, 0, 1))
        # 设置seg_array（seg_array）：重新排列指定轴的顺序，为后续矩阵乘法、卷积或张量重塑对齐维度；不改变元素总数。
        seg_array = np.transpose(seg_array, (2, 0, 1))
    
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('file name:', ct_file)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('shape:', ct_array.shape)

        # 设置ct_number（ct_number）：计算或取得 ct_file.split('.')[0]，供当前 preprocess_synapse_data.py 中的后续语句使用。
        ct_number = ct_file.split('.')[0]
        # 调用 if，执行当前 preprocess_synapse_data.py 所需的操作；参数决定处理对象和行为。
        if(split == 'test'):
    	    # 设置new_ct_name（new_ct_name）：计算或取得 ct_number.replace('img', 'case')+'.npy.h5'，供当前 preprocess_synapse_data.py 中的后续语句使用。
    	    new_ct_name = ct_number.replace('img', 'case')+'.npy.h5'
    	    # 设置hf（hf）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
    	    hf = h5py.File(os.path.join(save_path, new_ct_name), 'w')
    	    # 调用 hf.create_dataset，执行当前 preprocess_synapse_data.py 所需的操作；参数决定处理对象和行为。
    	    hf.create_dataset('image', data=ct_array)
    	    # 调用 hf.create_dataset，执行当前 preprocess_synapse_data.py 所需的操作；参数决定处理对象和行为。
    	    hf.create_dataset('label', data=seg_array)
    	    # 调用 hf.close，执行当前 preprocess_synapse_data.py 所需的操作；参数决定处理对象和行为。
    	    hf.close()
    	    # 跳过当前循环剩余步骤，直接处理下一个元素。
    	    continue
    	
        # 遍历 range(ct_array.shape[0])，每次将当前元素绑定给 s_idx，然后执行循环体。
        for s_idx in range(ct_array.shape[0]):
    	    # 设置ct_array_s（ct_array_s）：计算或取得 ct_array[s_idx, :, :]，供当前 preprocess_synapse_data.py 中的后续语句使用。
    	    ct_array_s = ct_array[s_idx, :, :]
    	    # 设置seg_array_s（seg_array_s）：计算或取得 seg_array[s_idx, :, :]，供当前 preprocess_synapse_data.py 中的后续语句使用。
    	    seg_array_s = seg_array[s_idx, :, :]
    	    # 设置slice_no（slice_no）：计算或取得 "{:03d}".format(s_idx)，供当前 preprocess_synapse_data.py 中的后续语句使用。
    	    slice_no = "{:03d}".format(s_idx)
    	    # 设置new_ct_name（new_ct_name）：计算或取得 ct_number.replace('img', 'case') + '_slice' + slice_no，供当前 preprocess_synapse_data.py 中的后续语句使用。
    	    new_ct_name = ct_number.replace('img', 'case') + '_slice' + slice_no
    	    # 调用 np.savez，执行当前 preprocess_synapse_data.py 所需的操作；参数决定处理对象和行为。
    	    np.savez(os.path.join(save_path, new_ct_name), image=ct_array_s, label=seg_array_s)

        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('already use {:.3f} min'.format((time() - start_time) / 60))
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print('-----------')

