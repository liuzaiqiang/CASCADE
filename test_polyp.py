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
    parser.add_argument('--dataset_name', default='all')
    parser.add_argument('--data_root', default=str(POLYP_ROOT))
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--polyp_protocol', choices=['internal', 'paper'], default='paper')
    parser.add_argument('--paper_root', default=None)
    parser.add_argument('--allow_candidate_checkpoint', action='store_true', help='explicit diagnostic evaluation of a historical Top-N candidate; not the paper best')
    opt = parser.parse_args()
    from lib.experiment_paths import check_checkpoint
    from pathlib import Path
    import json
    from lib.polyp_protocol import PAPER_DATASET, PAPER_TEST_COUNTS, canonical_test_name, pair_index
    from lib.project_paths import DATA_ROOT
    expected_dataset = PAPER_DATASET if opt.polyp_protocol == 'paper' else opt.dataset_name
    opt.pth_path = check_checkpoint(opt.pth_path, {'img_size': opt.testsize, 'dataset_name': expected_dataset})
    config = json.loads((Path(opt.pth_path).parent / 'config.json').read_text(encoding='utf-8'))
    if config.get('polyp_protocol', 'internal') != opt.polyp_protocol:
        raise ValueError('Training and testing polyp protocols differ')
    if opt.polyp_protocol == 'paper':
        opt.paper_root = str(Path(opt.paper_root or config['paper_root']).expanduser().resolve())
        if Path(opt.paper_root) != Path(config['paper_root']).resolve():
            raise ValueError('Paper root differs from the training protocol')
        names = list(PAPER_TEST_COUNTS) if opt.dataset_name == 'all' else [canonical_test_name(opt.dataset_name)]
        if config.get('checkpoint_policy') != 'author_test_soft_dice':
            raise ValueError('Historical non-author checkpoint policy; retrain using the author protocol')
        if Path(opt.pth_path).name != 'PolypPVT-CASCADE.pth':
            from utils.polyp_candidate_selection import is_archived_candidate
            if not opt.allow_candidate_checkpoint or not is_archived_candidate(opt.pth_path):
                raise ValueError('Author final test requires PolypPVT-CASCADE.pth; archived Top-N diagnostic needs --allow_candidate_checkpoint')
            print('DIAGNOSTIC_TOPN_CANDIDATE: not the author-selected global best', flush=True)
    else:
        names = [opt.dataset_name]
    
    #torch.cuda.set_device(0)  # set your gpu device
    
    model = PVT_CASCADE(pretrained=False)
    model.cuda()
    
    from lib.file_load_audit import audit_load
    with audit_load('segmentation_checkpoint', opt.pth_path, purpose='test', strict=True):
        model.load_state_dict(torch.load(opt.pth_path, map_location='cpu'), strict=True)
    model.eval()
    import csv
    summary = []
    for _data_name in names:

        ##### put data_path here #####
        if opt.polyp_protocol == 'paper':
            data_path = str(Path(opt.paper_root) / 'cascade_polyp_TestDataset' / _data_name)
            if len(pair_index(data_path)) != config["paper_counts"][_data_name]:
                raise ValueError('Unexpected paper test count: ' + _data_name)
        else:
            data_path = os.path.join(opt.data_root, _data_name, 'test')
        
        ##### save_path #####
        save_path = os.path.join(opt.output_dir, _data_name, '')

        os.makedirs(save_path, exist_ok=False)
        from lib.experiment_paths import record
        record(save_path, argparse.Namespace(**dict(vars(opt), evaluated_dataset=_data_name, test_path=data_path)),
               phase='test', family='polyp', checkpoint=opt.pth_path)
        # 同一份权重仅加载一次，五个测试集不得分别选择checkpoint。
        
        print('Evaluating ' + data_path)
        
        image_root = '{}/images/'.format(data_path)
        gt_root = '{}/masks/'.format(data_path)
        test_loader = test_dataset(image_root, gt_root, opt.testsize)
        num1 = test_loader.size
        DSC = 0.0
        JACARD = 0.0
        rows = []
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
            rows.append((name, dice, jacard))
            
        print('*****************************************************')
        with open(os.path.join(save_path, 'case_metrics.csv'), 'w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sample', 'dice', 'iou'])
            writer.writerows(rows)
        summary.append((_data_name, num1, DSC/num1, JACARD/num1))
        print('Dice Score: ' + str(DSC/num1))
        print('Jacard Score: ' + str(JACARD/num1))
        
        print(_data_name, 'Finish!')
        print('*****************************************************')

    with open(os.path.join(opt.output_dir, 'summary.csv'), 'x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'count', 'mean_dice', 'mean_iou'])
        writer.writerows(summary)
