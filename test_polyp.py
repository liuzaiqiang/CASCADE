from lib.project_paths import POLYP_ROOT
import torch
import torch.nn.functional as F
import numpy as np
import os, argparse
from scipy import misc
import cv2

from lib.networks import PVT_CASCADE
from utils.dataloader import test_dataset

if __name__ == '__main__':
    method_name = 'PolypPVT-CASCADE'
    parser = argparse.ArgumentParser()
    parser.add_argument('--testsize', type=int, default=352, help='testing size')
    parser.add_argument('--pth_path', type=str, required=True)
    parser.add_argument('--dataset_name', default='ColonDB')
    parser.add_argument('--data_root', default=str(POLYP_ROOT))
    parser.add_argument('--output_dir', required=True)
    opt = parser.parse_args()
    from lib.experiment_paths import check_checkpoint
    opt.pth_path = check_checkpoint(opt.pth_path, {'img_size': opt.testsize, 'dataset_name': opt.dataset_name})
    
    #torch.cuda.set_device(0)  # set your gpu device
    
    model = PVT_CASCADE(pretrained=False)
    model.cuda()
    
    for _data_name in [opt.dataset_name]:

        ##### put data_path here #####
        data_path = os.path.join(opt.data_root, _data_name, 'test')
        
        ##### save_path #####
        save_path = os.path.join(opt.output_dir, _data_name, '')

        os.makedirs(save_path, exist_ok=False)
        from lib.experiment_paths import record
        record(save_path, opt, phase='test', family='polyp', checkpoint=opt.pth_path)
        from lib.file_load_audit import audit_load
        with audit_load('segmentation_checkpoint', opt.pth_path, purpose='test', strict=True):
            model.load_state_dict(torch.load(opt.pth_path, map_location='cpu'), strict=True)
        model.eval()
        
        print('Evaluating ' + data_path)
        
        image_root = '{}/images/'.format(data_path)
        gt_root = '{}/masks/'.format(data_path)
        test_loader = test_dataset(image_root, gt_root, opt.testsize)
        num1 = test_loader.size
        DSC = 0.0
        JACARD = 0.0
        # No accumulation of large prediction/GT arrays in memory.
        for i in range(num1):
            image, gt, name = test_loader.load_data()
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            image = image.cuda()
            
            with torch.no_grad():
                res1, res2, res3, res4 = model(image) # forward
            
            # eval Dice
            res = F.upsample(res1 + res2 + res3 + res4, size=gt.shape, mode='bilinear', align_corners=False)

            res = res.sigmoid().data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            # 原作者逐图 min-max 保留；存储真正用于指标的二值掩膜而非软概率。        
            
            input = np.where(res >= 0.5, 1, 0)
            target = np.where(np.array(gt) >= 0.5, 1, 0)
            if not cv2.imwrite(save_path+name, (input*255).astype(np.uint8)):
                raise IOError('Failed to save prediction: ' + name)
            
            # Current sample already persisted; no need to retain full arrays.
            
            N = gt.shape
            smooth = 1
            input_flat = np.reshape(input, (-1))
            target_flat = np.reshape(target, (-1))
            intersection = (input_flat * target_flat)
            union = input_flat + target_flat - intersection
            
            jacard = ((np.sum(intersection)+smooth)/(np.sum(union)+smooth))
            jacard = '{:.4f}'.format(jacard)
            jacard = float(jacard)
            JACARD += jacard
            
            dice = (2 * intersection.sum() + smooth) / (input.sum() + target.sum() + smooth)
            dice = '{:.4f}'.format(dice)
            dice = float(dice)
            DSC += dice
            
        print('*****************************************************')
        print('Dice Score: ' + str(DSC/num1))
        print('Jacard Score: ' + str(JACARD/num1))
        
        print(_data_name, 'Finish!')
        print('*****************************************************')
