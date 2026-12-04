# 导入 os，使后续代码可以访问对应库的接口。
import os
# 从 PIL 引入 Image，供本文件的dataloader.py逻辑调用。
from PIL import Image
# 导入 torch.utils.data as data，使后续代码可以访问对应库的接口。
import torch.utils.data as data
# 导入 torchvision.transforms as transforms，使后续代码可以访问对应库的接口。
import torchvision.transforms as transforms
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 random，使后续代码可以访问对应库的接口。
import random
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 从 lib.file_load_audit 引入 audit_load，供本文件的dataloader.py逻辑调用。
from lib.file_load_audit import audit_load
# 从 lib.polyp_protocol 引入 pair_index，供本文件的dataloader.py逻辑调用。
from lib.polyp_protocol import pair_index
# 从 pathlib 引入 Path，供本文件的dataloader.py逻辑调用。
from pathlib import Path


# 定义 PolypDataset 类，继承 data.Dataset；将相关状态与操作封装为可复用对象。
class PolypDataset(data.Dataset):
    """
    dataloader for polyp segmentation tasks
    """
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, image_root, gt_root, trainsize, augmentations):
        # 设置self.trainsize（self.trainsize）：计算或取得 trainsize，供当前 __init__ 中的后续语句使用。
        self.trainsize = trainsize
        # 设置self.augmentations（self.augmentations）：计算或取得 augmentations，供当前 __init__ 中的后续语句使用。
        self.augmentations = augmentations
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print(self.augmentations)
        # 设置pairs（pairs）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        pairs = pair_index(Path(image_root).parent)
        # 检查条件 Path(gt_root).resolve() != (Path(image_root).parent / 'masks').resolve()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if Path(gt_root).resolve() != (Path(image_root).parent / 'masks').resolve():
            # 显式抛出异常 ValueError('Expected matching images/masks directories')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Expected matching images/masks directories')
        # 设置self.images（self.images）：计算或取得 [str(image) for image, _ in pairs]，供当前 __init__ 中的后续语句使用。
        self.images = [str(image) for image, _ in pairs]
        # 设置self.gts（self.gts）：计算或取得 [str(mask) for _, mask in pairs]，供当前 __init__ 中的后续语句使用。
        self.gts = [str(mask) for _, mask in pairs]
        # 调用 self.filter_files，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self.filter_files()
        # 设置self.size（self.size）：计算或取得 len(self.images)，供当前 __init__ 中的后续语句使用。
        self.size = len(self.images)
        # 检查条件 self.augmentations == 'True'；仅条件成立时进入下方分支，否则继续检查后续分支。
        if self.augmentations == 'True':
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            print('Using RandomRotation, RandomFlip')
            # 设置self.img_transform（self.img_transform）：计算或取得 transforms.Compose([，供当前 __init__ 中的后续语句使用。
            self.img_transform = transforms.Compose([
                # 调用 transforms.RandomRotation，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.RandomRotation(90, resample=False, expand=False, center=None, fill=None),
                # 调用 transforms.RandomVerticalFlip，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.RandomVerticalFlip(p=0.5),
                # 调用 transforms.RandomHorizontalFlip，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.RandomHorizontalFlip(p=0.5),
                # 调用 transforms.Resize，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.Resize((self.trainsize, self.trainsize)),
                # 调用 transforms.ToTensor，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.ToTensor(),
                # 调用 transforms.Normalize，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
            # 设置self.gt_transform（self.gt_transform）：计算或取得 transforms.Compose([，供当前 __init__ 中的后续语句使用。
            self.gt_transform = transforms.Compose([
                # 调用 transforms.RandomRotation，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.RandomRotation(90, resample=False, expand=False, center=None, fill=None),
                # 调用 transforms.RandomVerticalFlip，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.RandomVerticalFlip(p=0.5),
                # 调用 transforms.RandomHorizontalFlip，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.RandomHorizontalFlip(p=0.5),
                # 调用 transforms.Resize，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.Resize((self.trainsize, self.trainsize)),
                # 调用 transforms.ToTensor，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.ToTensor()])
            
        # 上述条件不成立时执行此备用分支。
        else:
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            print('no augmentation')
            # 设置self.img_transform（self.img_transform）：计算或取得 transforms.Compose([，供当前 __init__ 中的后续语句使用。
            self.img_transform = transforms.Compose([
                # 调用 transforms.Resize，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.Resize((self.trainsize, self.trainsize)),
                # 调用 transforms.ToTensor，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.ToTensor(),
                # 调用 transforms.Normalize，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
            
            # 设置self.gt_transform（self.gt_transform）：计算或取得 transforms.Compose([，供当前 __init__ 中的后续语句使用。
            self.gt_transform = transforms.Compose([
                # 调用 transforms.Resize，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.Resize((self.trainsize, self.trainsize)),
                # 调用 transforms.ToTensor，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
                transforms.ToTensor()])
            

    # 定义 __getitem__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __getitem__(self, index):
        
        # 设置输入图像（image）：计算或取得 self.rgb_loader(self.images[index])，供当前 __getitem__ 中的后续语句使用。
        image = self.rgb_loader(self.images[index])
        # 设置真实掩膜（gt）：计算或取得 self.binary_loader(self.gts[index])，供当前 __getitem__ 中的后续语句使用。
        gt = self.binary_loader(self.gts[index])
        
        # 设置随机种子（seed）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
        seed = np.random.randint(2147483647) # make a seed with numpy generator 
        # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
        random.seed(seed) # apply this seed to img tranfsorms
        # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
        torch.manual_seed(seed) # needed for torchvision 0.7
        # 检查条件 self.img_transform is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
        if self.img_transform is not None:
            # 设置输入图像（image）：计算或取得 self.img_transform(image)，供当前 __getitem__ 中的后续语句使用。
            image = self.img_transform(image)
            
        # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
        random.seed(seed) # apply this seed to img tranfsorms
        # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
        torch.manual_seed(seed) # needed for torchvision 0.7
        # 检查条件 self.gt_transform is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
        if self.gt_transform is not None:
            # 设置真实掩膜（gt）：计算或取得 self.gt_transform(gt)，供当前 __getitem__ 中的后续语句使用。
            gt = self.gt_transform(gt)
        # 结束当前函数并将 image, gt 返回调用者，作为后续计算或判断的输入。
        return image, gt

    # 定义 filter_files 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def filter_files(self):
        # 断言 len(self.images) == len(self.gts)；不满足时立即报错，防止错误配置或张量继续传播。
        assert len(self.images) == len(self.gts)
        # 设置输入图像批次（images）：计算或取得 []，供当前 filter_files 中的后续语句使用。
        images = []
        # 设置gts（gts）：计算或取得 []，供当前 filter_files 中的后续语句使用。
        gts = []
        # 遍历 zip(self.images, self.gts)，每次将当前元素绑定给 img_path, gt_path，然后执行循环体。
        for img_path, gt_path in zip(self.images, self.gts):
            # 进入上下文 audit_load('Polyp_pair_header', img_path, group=os.path.dirname(img_path),；退出时由上下文管理器负责释放资源或恢复状态。
            with audit_load('Polyp_pair_header', img_path, group=os.path.dirname(img_path),
                            # 设置mask_path（mask_path）：计算或取得 gt_path, first_sample=True):，供当前 filter_files 中的后续语句使用。
                            mask_path=gt_path, first_sample=True):
                # 进入上下文 Image.open(img_path) as img, Image.open(gt_path) as gt；退出时由上下文管理器负责释放资源或恢复状态。
                with Image.open(img_path) as img, Image.open(gt_path) as gt:
                    # 检查条件 img.size != gt.size；仅条件成立时进入下方分支，否则继续检查后续分支。
                    if img.size != gt.size:
                        # 显式抛出异常 ValueError('Image/mask size mismatch: ' + img_path + ' / ' + gt_path)，停止当前无效流程，保留报错信息供排查。
                        raise ValueError('Image/mask size mismatch: ' + img_path + ' / ' + gt_path)
            # 检查条件 os.path.splitext(os.path.basename(img_path))[0] != os.path.splitext(os.path.basename(gt_path))[0]；仅条件成立时进入下方分支，否则继续检查后续分支。
            if os.path.splitext(os.path.basename(img_path))[0] != os.path.splitext(os.path.basename(gt_path))[0]:
                # 显式抛出异常 ValueError('Image/mask ID mismatch: ' + img_path + ' / ' + gt_path)，停止当前无效流程，保留报错信息供排查。
                raise ValueError('Image/mask ID mismatch: ' + img_path + ' / ' + gt_path)
            # 将本次结果追加到 images，保留现有列表记录供后续汇总。
            images.append(img_path)
            # 将本次结果追加到 gts，保留现有列表记录供后续汇总。
            gts.append(gt_path)
        # 设置self.images（self.images）：计算或取得 images，供当前 filter_files 中的后续语句使用。
        self.images = images
        # 设置self.gts（self.gts）：计算或取得 gts，供当前 filter_files 中的后续语句使用。
        self.gts = gts

    # 定义 rgb_loader 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def rgb_loader(self, path):
        # 进入上下文 audit_load('Polyp_image', path, group=os.path.dirname(path), first_sample=True) as audit；退出时由上下文管理器负责释放资源或恢复状态。
        with audit_load('Polyp_image', path, group=os.path.dirname(path), first_sample=True) as audit:
            # 进入上下文 open(path, 'rb') as f；退出时由上下文管理器负责释放资源或恢复状态。
            with open(path, 'rb') as f:
                # 设置img（img）：计算或取得 Image.open(f)，供当前 rgb_loader 中的后续语句使用。
                img = Image.open(f)
                # 设置decoded（decoded）：计算或取得 img.convert('RGB')，供当前 rgb_loader 中的后续语句使用。
                decoded = img.convert('RGB')
            # 调用 audit.update，执行当前 rgb_loader 所需的操作；参数决定处理对象和行为。
            audit.update(size=list(decoded.size), mode=decoded.mode)
            # 结束当前函数并将 decoded 返回调用者，作为后续计算或判断的输入。
            return decoded

    # 定义 binary_loader 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def binary_loader(self, path):
        # 进入上下文 audit_load('Polyp_mask', path, group=os.path.dirname(path), first_sample=True) as audit；退出时由上下文管理器负责释放资源或恢复状态。
        with audit_load('Polyp_mask', path, group=os.path.dirname(path), first_sample=True) as audit:
            # 进入上下文 open(path, 'rb') as f；退出时由上下文管理器负责释放资源或恢复状态。
            with open(path, 'rb') as f:
                # 设置img（img）：计算或取得 Image.open(f)，供当前 binary_loader 中的后续语句使用。
                img = Image.open(f)
                # 设置decoded（decoded）：计算或取得 img.convert('L')，供当前 binary_loader 中的后续语句使用。
                decoded = img.convert('L')
            # 调用 audit.update，执行当前 binary_loader 所需的操作；参数决定处理对象和行为。
            audit.update(size=list(decoded.size), mode=decoded.mode)
            # 结束当前函数并将 decoded 返回调用者，作为后续计算或判断的输入。
            return decoded

    # 定义 convert2polar 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def convert2polar(self, img, gt):
    
    	# 设置center（center）：计算或取得 polar_transformations.centroid(gt)，供当前 convert2polar 中的后续语句使用。
    	center = polar_transformations.centroid(gt)
    	# 设置img（img）：计算或取得 polar_transformations.to_polar(img, center)，供当前 convert2polar 中的后续语句使用。
    	img = polar_transformations.to_polar(img, center)
    	# 设置真实掩膜（gt）：计算或取得 polar_transformations.to_polar(gt, center)，供当前 convert2polar 中的后续语句使用。
    	gt = polar_transformations.to_polar(gt, center)
    	
    	# 结束当前函数并将 img, gt 返回调用者，作为后续计算或判断的输入。
    	return img, gt
            #center_max_shift = 0.05 * LesionDataset.height
            #center = np.array(center)
            #center = (
               #center[0] + np.random.uniform(-center_max_shift, center_max_shift),
               #center[1] + np.random.uniform(-center_max_shift, center_max_shift))
    ## to PyTorch expected format
    #input = input.transpose(2, 0, 1)
    #label = np.expand_dims(label, axis=-1)
    #label = label.transpose(2, 0, 1)

    #input_tensor = torch.from_numpy(input)
    
    # 定义 resize 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def resize(self, img, gt):
        # 断言 img.size == gt.size；不满足时立即报错，防止错误配置或张量继续传播。
        assert img.size == gt.size
        # 设置w, h（w, h）：计算或取得 img.size，供当前 resize 中的后续语句使用。
        w, h = img.size
        # 检查条件 h < self.trainsize or w < self.trainsize；仅条件成立时进入下方分支，否则继续检查后续分支。
        if h < self.trainsize or w < self.trainsize:
            # 设置空间高度（h）：计算或取得 max(h, self.trainsize)，供当前 resize 中的后续语句使用。
            h = max(h, self.trainsize)
            # 设置空间宽度（w）：计算或取得 max(w, self.trainsize)，供当前 resize 中的后续语句使用。
            w = max(w, self.trainsize)
            # 结束当前函数并将 img.resize((w, h), Image.BILINEAR), gt.resize((w, h), Image.NEAREST) 返回调用者，作为后续计算或判断的输入。
            return img.resize((w, h), Image.BILINEAR), gt.resize((w, h), Image.NEAREST)
        # 上述条件不成立时执行此备用分支。
        else:
            # 结束当前函数并将 img, gt 返回调用者，作为后续计算或判断的输入。
            return img, gt

    # 定义 __len__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __len__(self):
        # 结束当前函数并将 self.size 返回调用者，作为后续计算或判断的输入。
        return self.size


# 定义 get_loader 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def get_loader(image_root, gt_root, batchsize, trainsize, shuffle=True, num_workers=4, pin_memory=True, augmentation=False):

    # 设置dataset（dataset）：计算或取得 PolypDataset(image_root, gt_root, trainsize, augmentation)，供当前 get_loader 中的后续语句使用。
    dataset = PolypDataset(image_root, gt_root, trainsize, augmentation)
    # 设置data_loader（data_loader）：构造数据加载器，按配置批量读取样本；shuffle、worker及batch_size决定读取方式。
    data_loader = data.DataLoader(dataset=dataset,
                                  # 设置批量大小（batch_size）：计算或取得 batchsize,，供当前 get_loader 中的后续语句使用。
                                  batch_size=batchsize,
                                  # 设置shuffle（shuffle）：计算或取得 shuffle,，供当前 get_loader 中的后续语句使用。
                                  shuffle=shuffle,
                                  # 设置num_workers（num_workers）：计算或取得 num_workers,，供当前 get_loader 中的后续语句使用。
                                  num_workers=num_workers,
                                  # 设置pin_memory（pin_memory）：计算或取得 pin_memory)，供当前 get_loader 中的后续语句使用。
                                  pin_memory=pin_memory)
    # 结束当前函数并将 data_loader 返回调用者，作为后续计算或判断的输入。
    return data_loader


# 定义 test_dataset 类；将相关状态与操作封装为可复用对象。
class test_dataset:
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, image_root, gt_root, testsize):
        # 设置self.testsize（self.testsize）：计算或取得 testsize，供当前 __init__ 中的后续语句使用。
        self.testsize = testsize
        # 设置pairs（pairs）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        pairs = pair_index(Path(image_root).parent)
        # 检查条件 Path(gt_root).resolve() != (Path(image_root).parent / 'masks').resolve()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if Path(gt_root).resolve() != (Path(image_root).parent / 'masks').resolve():
            # 显式抛出异常 ValueError('Expected matching images/masks directories')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Expected matching images/masks directories')
        # 设置self.images（self.images）：计算或取得 [str(image) for image, _ in pairs]，供当前 __init__ 中的后续语句使用。
        self.images = [str(image) for image, _ in pairs]
        # 设置self.gts（self.gts）：计算或取得 [str(mask) for _, mask in pairs]，供当前 __init__ 中的后续语句使用。
        self.gts = [str(mask) for _, mask in pairs]
        # 设置self.transform（self.transform）：计算或取得 transforms.Compose([，供当前 __init__ 中的后续语句使用。
        self.transform = transforms.Compose([
            # 调用 transforms.Resize，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            transforms.Resize((self.testsize, self.testsize)),
            # 调用 transforms.ToTensor，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            transforms.ToTensor(),
            # 调用 transforms.Normalize，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        # 设置self.gt_transform（self.gt_transform）：计算或取得 transforms.ToTensor()，供当前 __init__ 中的后续语句使用。
        self.gt_transform = transforms.ToTensor()
        # 检查条件 not self.images or len(self.images) != len(self.gts)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not self.images or len(self.images) != len(self.gts):
            # 显式抛出异常 ValueError('Empty or unmatched polyp image/mask set')，停止当前无效流程，保留报错信息供排查。
            raise ValueError('Empty or unmatched polyp image/mask set')
        # 遍历 zip(self.images, self.gts)，每次将当前元素绑定给 a, b，然后执行循环体。
        for a, b in zip(self.images, self.gts):
            # 检查条件 os.path.splitext(os.path.basename(a))[0] != os.path.splitext(os.path.basename(b))[0]；仅条件成立时进入下方分支，否则继续检查后续分支。
            if os.path.splitext(os.path.basename(a))[0] != os.path.splitext(os.path.basename(b))[0]:
                # 显式抛出异常 ValueError('Image/mask ID mismatch: ' + a + ' / ' + b)，停止当前无效流程，保留报错信息供排查。
                raise ValueError('Image/mask ID mismatch: ' + a + ' / ' + b)
            # 进入上下文 audit_load('Polyp_pair_header', a, group=os.path.dirname(a),；退出时由上下文管理器负责释放资源或恢复状态。
            with audit_load('Polyp_pair_header', a, group=os.path.dirname(a),
                            # 设置mask_path（mask_path）：计算或取得 b, first_sample=True):，供当前 __init__ 中的后续语句使用。
                            mask_path=b, first_sample=True):
                # 进入上下文 Image.open(a) as im, Image.open(b) as gt；退出时由上下文管理器负责释放资源或恢复状态。
                with Image.open(a) as im, Image.open(b) as gt:
                    # 检查条件 im.size != gt.size；仅条件成立时进入下方分支，否则继续检查后续分支。
                    if im.size != gt.size:
                        # 显式抛出异常 ValueError('Image/mask size mismatch: ' + a)，停止当前无效流程，保留报错信息供排查。
                        raise ValueError('Image/mask size mismatch: ' + a)
        # 设置self.size（self.size）：计算或取得 len(self.images)，供当前 __init__ 中的后续语句使用。
        self.size = len(self.images)
        # 设置self.index（self.index）：计算或取得 0，供当前 __init__ 中的后续语句使用。
        self.index = 0

    # 定义 load_data 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def load_data(self):
        # 设置输入图像（image）：计算或取得 self.rgb_loader(self.images[self.index])，供当前 load_data 中的后续语句使用。
        image = self.rgb_loader(self.images[self.index])
        # 设置输入图像（image）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
        image = self.transform(image).unsqueeze(0)
        # 设置真实掩膜（gt）：计算或取得 self.binary_loader(self.gts[self.index])，供当前 load_data 中的后续语句使用。
        gt = self.binary_loader(self.gts[self.index])
        # 设置name（name）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        name = Path(self.images[self.index]).stem + '.png'
        # 更新self.index（self.index）：计算或取得 1，供当前 load_data 中的后续语句使用。
        self.index += 1
        # 结束当前函数并将 image, gt, name 返回调用者，作为后续计算或判断的输入。
        return image, gt, name

    # 定义 rgb_loader 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def rgb_loader(self, path):
        # 进入上下文 audit_load('Polyp_image', path, group=os.path.dirname(path), first_sample=True) as audit；退出时由上下文管理器负责释放资源或恢复状态。
        with audit_load('Polyp_image', path, group=os.path.dirname(path), first_sample=True) as audit:
            # 进入上下文 open(path, 'rb') as f；退出时由上下文管理器负责释放资源或恢复状态。
            with open(path, 'rb') as f:
                # 设置img（img）：计算或取得 Image.open(f)，供当前 rgb_loader 中的后续语句使用。
                img = Image.open(f)
                # 设置decoded（decoded）：计算或取得 img.convert('RGB')，供当前 rgb_loader 中的后续语句使用。
                decoded = img.convert('RGB')
            # 调用 audit.update，执行当前 rgb_loader 所需的操作；参数决定处理对象和行为。
            audit.update(size=list(decoded.size), mode=decoded.mode)
            # 结束当前函数并将 decoded 返回调用者，作为后续计算或判断的输入。
            return decoded

    # 定义 binary_loader 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def binary_loader(self, path):
        # 进入上下文 audit_load('Polyp_mask', path, group=os.path.dirname(path), first_sample=True) as audit；退出时由上下文管理器负责释放资源或恢复状态。
        with audit_load('Polyp_mask', path, group=os.path.dirname(path), first_sample=True) as audit:
            # 进入上下文 open(path, 'rb') as f；退出时由上下文管理器负责释放资源或恢复状态。
            with open(path, 'rb') as f:
                # 设置img（img）：计算或取得 Image.open(f)，供当前 binary_loader 中的后续语句使用。
                img = Image.open(f)
                # 设置decoded（decoded）：计算或取得 img.convert('L')，供当前 binary_loader 中的后续语句使用。
                decoded = img.convert('L')
            # 调用 audit.update，执行当前 binary_loader 所需的操作；参数决定处理对象和行为。
            audit.update(size=list(decoded.size), mode=decoded.mode)
            # 结束当前函数并将 decoded 返回调用者，作为后续计算或判断的输入。
            return decoded
