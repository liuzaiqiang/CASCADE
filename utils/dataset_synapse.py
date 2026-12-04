# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 random，使后续代码可以访问对应库的接口。
import random
# 导入 h5py，使后续代码可以访问对应库的接口。
import h5py
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 cv2，使后续代码可以访问对应库的接口。
import cv2
# 从 scipy 引入 ndimage，供本文件的dataset_synapse.py逻辑调用。
from scipy import ndimage
# 从 scipy.ndimage.interpolation 引入 zoom，供本文件的dataset_synapse.py逻辑调用。
from scipy.ndimage.interpolation import zoom
# 从 torch.utils.data 引入 Dataset，供本文件的dataset_synapse.py逻辑调用。
from torch.utils.data import Dataset
# 从 lib.file_load_audit 引入 audit_load，供本文件的dataset_synapse.py逻辑调用。
from lib.file_load_audit import audit_load


# 定义 random_rot_flip 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def random_rot_flip(image, label):
    # 设置k（k）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
    k = np.random.randint(0, 4)
    # 设置输入图像（image）：计算或取得 np.rot90(image, k)，供当前 random_rot_flip 中的后续语句使用。
    image = np.rot90(image, k)
    # 设置真实分割标签（label）：计算或取得 np.rot90(label, k)，供当前 random_rot_flip 中的后续语句使用。
    label = np.rot90(label, k)
    # 设置axis（axis）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
    axis = np.random.randint(0, 2)
    # 设置输入图像（image）：计算或取得 np.flip(image, axis=axis).copy()，供当前 random_rot_flip 中的后续语句使用。
    image = np.flip(image, axis=axis).copy()
    # 设置真实分割标签（label）：计算或取得 np.flip(label, axis=axis).copy()，供当前 random_rot_flip 中的后续语句使用。
    label = np.flip(label, axis=axis).copy()
    # 结束当前函数并将 image, label 返回调用者，作为后续计算或判断的输入。
    return image, label


# 定义 random_rotate 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def random_rotate(image, label):
    # 设置angle（angle）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
    angle = np.random.randint(-20, 20)
    # 设置输入图像（image）：计算或取得 ndimage.rotate(image, angle, order=0, reshape=False)，供当前 random_rotate 中的后续语句使用。
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    # 设置真实分割标签（label）：计算或取得 ndimage.rotate(label, angle, order=0, reshape=False)，供当前 random_rotate 中的后续语句使用。
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    # 结束当前函数并将 image, label 返回调用者，作为后续计算或判断的输入。
    return image, label


# 定义 RandomGenerator 类，继承 object；将相关状态与操作封装为可复用对象。
class RandomGenerator(object):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, output_size):
        # 设置self.output_size（self.output_size）：计算或取得 output_size，供当前 __init__ 中的后续语句使用。
        self.output_size = output_size

    # 定义 __call__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __call__(self, sample):
        # 设置image, label（image, label）：计算或取得 sample['image'], sample['label']，供当前 __call__ 中的后续语句使用。
        image, label = sample['image'], sample['label']

        # 检查条件 random.random() > 0.5；仅条件成立时进入下方分支，否则继续检查后续分支。
        if random.random() > 0.5:
            # 设置image, label（image, label）：计算或取得 random_rot_flip(image, label)，供当前 __call__ 中的后续语句使用。
            image, label = random_rot_flip(image, label)
        # 检查条件 random.random() > 0.5；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif random.random() > 0.5:
            # 设置image, label（image, label）：计算或取得 random_rotate(image, label)，供当前 __call__ 中的后续语句使用。
            image, label = random_rotate(image, label)
        # 设置x, y（x, y）：计算或取得 image.shape，供当前 __call__ 中的后续语句使用。
        x, y = image.shape
        # 检查条件 x != self.output_size[0] or y != self.output_size[1]；仅条件成立时进入下方分支，否则继续检查后续分支。
        if x != self.output_size[0] or y != self.output_size[1]:
            # 设置输入图像（image）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            # 设置真实分割标签（label）：按照指定输出尺寸/缩放率和插值方法进行重采样；标签与连续特征必须使用各自适合的插值策略。
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        # 设置输入图像（image）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        # 设置真实分割标签（label）：计算或取得 torch.from_numpy(label.astype(np.float32))，供当前 __call__ 中的后续语句使用。
        label = torch.from_numpy(label.astype(np.float32))
        # 设置sample（sample）：初始化容器，随后按需要填充数据或记录。
        sample = {'image': image, 'label': label.long()}
        # 结束当前函数并将 sample 返回调用者，作为后续计算或判断的输入。
        return sample


# 定义 Synapse_dataset 类，继承 Dataset；将相关状态与操作封装为可复用对象。
class Synapse_dataset(Dataset):
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, base_dir, list_dir, split, nclass=9, transform=None):
        # 设置self.transform（self.transform）：计算或取得 transform # using transform in torch!，供当前 __init__ 中的后续语句使用。
        self.transform = transform  # using transform in torch!
        # 设置self.split（self.split）：计算或取得 split，供当前 __init__ 中的后续语句使用。
        self.split = split
        # 设置list_path（list_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        list_path = os.path.join(list_dir, self.split+'.txt')
        # 进入上下文 audit_load('Synapse_split_list', list_path, split=self.split) as audit；退出时由上下文管理器负责释放资源或恢复状态。
        with audit_load('Synapse_split_list', list_path, split=self.split) as audit:
            # 进入上下文 open(list_path, encoding="utf-8") as stream；退出时由上下文管理器负责释放资源或恢复状态。
            with open(list_path, encoding="utf-8") as stream:
                # 设置self.sample_list（self.sample_list）：计算或取得 [line.strip() for line in stream if line.strip()]，供当前 __init__ 中的后续语句使用。
                self.sample_list = [line.strip() for line in stream if line.strip()]
            # 检查条件 not self.sample_list；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not self.sample_list:
                # 显式抛出异常 ValueError("Empty Synapse split: " + self.split)，停止当前无效流程，保留报错信息供排查。
                raise ValueError("Empty Synapse split: " + self.split)
            # 设置audit['sample_count']（audit['sample_count']）：计算或取得 len(self.sample_list)，供当前 __init__ 中的后续语句使用。
            audit['sample_count'] = len(self.sample_list)
        # 设置self.data_dir（self.data_dir）：计算或取得 base_dir，供当前 __init__ 中的后续语句使用。
        self.data_dir = base_dir
        # 设置self.nclass（self.nclass）：计算或取得 nclass，供当前 __init__ 中的后续语句使用。
        self.nclass = nclass

    # 定义 __len__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __len__(self):
        # 结束当前函数并将 len(self.sample_list) 返回调用者，作为后续计算或判断的输入。
        return len(self.sample_list)

    # 定义 __getitem__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __getitem__(self, idx):
        # 检查条件 self.split == "train"；仅条件成立时进入下方分支，否则继续检查后续分支。
        if self.split == "train":
            # 设置slice_name（slice_name）：计算或取得 self.sample_list[idx].strip('\n')，供当前 __getitem__ 中的后续语句使用。
            slice_name = self.sample_list[idx].strip('\n')
            # 设置data_path（data_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            data_path = os.path.join(self.data_dir, slice_name+'.npz')
            # 进入上下文 audit_load('Synapse_sample_'+self.split, data_path, group=os.path.dirname(data_path),；退出时由上下文管理器负责释放资源或恢复状态。
            with audit_load('Synapse_sample_'+self.split, data_path, group=os.path.dirname(data_path),
                            # 设置split（split）：计算或取得 self.split, first_sample=True, format='NPZ') as audit:，供当前 __getitem__ 中的后续语句使用。
                            split=self.split, first_sample=True, format='NPZ') as audit:
                # 进入上下文 np.load(data_path, allow_pickle=False) as data；退出时由上下文管理器负责释放资源或恢复状态。
                with np.load(data_path, allow_pickle=False) as data:
                    # 设置image, label（image, label）：计算或取得 data['image'], data['label']，供当前 __getitem__ 中的后续语句使用。
                    image, label = data['image'], data['label']
                # 调用 audit.update，执行当前 __getitem__ 所需的操作；参数决定处理对象和行为。
                audit.update(image_shape=list(image.shape), label_shape=list(label.shape),
                             # 设置image_dtype（image_dtype）：计算或取得 str(image.dtype), label_dtype=str(label.dtype))，供当前 __getitem__ 中的后续语句使用。
                             image_dtype=str(image.dtype), label_dtype=str(label.dtype))
            #print(image.shape)
            #image = np.reshape(image, (512, 512))
            #image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            #label = np.reshape(label, (512, 512))
            
            
        # 上述条件不成立时执行此备用分支。
        else:
            # 设置vol_name（vol_name）：计算或取得 self.sample_list[idx].strip('\n')，供当前 __getitem__ 中的后续语句使用。
            vol_name = self.sample_list[idx].strip('\n')
            # 设置filepath（filepath）：计算或取得 self.data_dir + "/{}.npy.h5".format(vol_name)，供当前 __getitem__ 中的后续语句使用。
            filepath = self.data_dir + "/{}.npy.h5".format(vol_name)
            # 进入上下文 audit_load('Synapse_sample_'+self.split, filepath, group=os.path.dirname(filepath),；退出时由上下文管理器负责释放资源或恢复状态。
            with audit_load('Synapse_sample_'+self.split, filepath, group=os.path.dirname(filepath),
                            # 设置split（split）：计算或取得 self.split, first_sample=True, format='H5') as audit:，供当前 __getitem__ 中的后续语句使用。
                            split=self.split, first_sample=True, format='H5') as audit:
                # 进入上下文 h5py.File(filepath, 'r') as data；退出时由上下文管理器负责释放资源或恢复状态。
                with h5py.File(filepath, 'r') as data:
                    # 设置image, label（image, label）：计算或取得 data['image'][:], data['label'][:]，供当前 __getitem__ 中的后续语句使用。
                    image, label = data['image'][:], data['label'][:]
                # 调用 audit.update，执行当前 __getitem__ 所需的操作；参数决定处理对象和行为。
                audit.update(image_shape=list(image.shape), label_shape=list(label.shape),
                             # 设置image_dtype（image_dtype）：计算或取得 str(image.dtype), label_dtype=str(label.dtype))，供当前 __getitem__ 中的后续语句使用。
                             image_dtype=str(image.dtype), label_dtype=str(label.dtype))
            #image = np.reshape(image, (image.shape[2], 512, 512))
            #label = np.reshape(label, (label.shape[2], 512, 512))
            #label[label==5]= 0
            #label[label==9]= 0
            #label[label==10]= 0
            #label[label==12]= 0
            #label[label==13]= 0
            #label[label==11]= 5

        # EMCAD/TransUNet 公共预处理数据已是 0..8，不得再次执行原作者14类转换。
        # 原始转换会把合法类别5删除；14类原始数据应使用独立预处理协议。
        # label[label==5]=0; label[label==9]=0; label[label==10]=0
        # label[label==12]=0; label[label==13]=0; label[label==11]=5
        if (image.shape != label.shape or not np.isfinite(image).all()
                or not np.isfinite(label).all() or not np.isin(label, np.arange(self.nclass)).all()):
            # 显式抛出异常 ValueError("Invalid Synapse shape/image/label: " + self.sample_list[idx])，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Invalid Synapse shape/image/label: " + self.sample_list[idx])
            
        # 设置sample（sample）：初始化容器，随后按需要填充数据或记录。
        sample = {'image': image, 'label': label}
        # 检查条件 self.transform；仅条件成立时进入下方分支，否则继续检查后续分支。
        if self.transform:
            # 设置sample（sample）：计算或取得 self.transform(sample)，供当前 __getitem__ 中的后续语句使用。
            sample = self.transform(sample)
        # 设置sample['case_name']（sample['case_name']）：计算或取得 self.sample_list[idx].strip('\n')，供当前 __getitem__ 中的后续语句使用。
        sample['case_name'] = self.sample_list[idx].strip('\n')
        # 结束当前函数并将 sample 返回调用者，作为后续计算或判断的输入。
        return sample
