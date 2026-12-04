from lib.project_paths import SYNAPSE_ROOT
import argparse
import logging
import os
import random
import sys
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.dataset_synapse import Synapse_dataset
from utils.utils import test_single_volume
from utils.synapse_metrics import summarize_volume_metrics

from lib.networks import TransCASCADE, PVT_CASCADE
from lib.cnn_vit_backbone import CONFIGS as CONFIGS_ViT_seg

parser = argparse.ArgumentParser()
parser.add_argument('--volume_path', type=str,
                    default=str(SYNAPSE_ROOT / 'test_vol_h5'), help='root dir for validation volume data')
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--list_dir', type=str,
                    default=str(SYNAPSE_ROOT / 'lists' / 'lists_Synapse'), help='list dir')

parser.add_argument('--max_iterations', type=int,default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int, default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24,
                    help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument('--is_savenii', action="store_true", help='whether to save results during inference')

parser.add_argument('--n_skip', type=int, default=3, help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16', help='select one vit model')

parser.add_argument('--test_save_dir', type=str, default='predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.0001, help='segmentation network learning rate')
parser.add_argument('--seed', type=int, default=2222, help='random seed')
parser.add_argument('--vit_patches_size', type=int, default=16, help='vit_patches_size, default is 16')
parser.add_argument('--model_variant', choices=['PVT-CASCADE', 'TransCASCADE'], default='TransCASCADE')
parser.add_argument('--pretrained_weight', default=None)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--eval_split', choices=['test_vol'], default='test_vol')
parser.add_argument('--output_dir', default=None)
parser.add_argument('--max_cases', type=int, default=0)
parser.add_argument('--smoke_test', action='store_true', help='Explicit limited interface test of a smoke checkpoint; not a formal result')
parser.add_argument('--save_png', action='store_true')
args = parser.parse_args()

if(args.num_classes == 14):
    classes = ['spleen', 'right kidney', 'left kidney', 'gallbladder', 'esophagus', 'liver', 'stomach', 'aorta', 'inferior vena cava', 'portal vein and splenic vein', 'pancreas', 'right adrenal gland', 'left adrenal gland']
else:
    # 原作者14类压缩协议顺序（不适用于当前公共9类数据）：
    # classes = ['spleen', 'right kidney', 'left kidney', 'gallbladder', 'pancreas', 'liver', 'stomach', 'aorta']
    classes = ['aorta', 'gallbladder', 'left kidney', 'right kidney', 'liver', 'pancreas', 'spleen', 'stomach']

@torch.no_grad()
def inference(args, model, test_save_path=None):
    db_test = args.Dataset(base_dir=args.volume_path, split=args.eval_split, list_dir=args.list_dir, nclass=args.num_classes)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    model.eval()
    metric_list = []
    rows = []
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        h, w = sampled_batch["image"].size()[2:]
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        metric_i = test_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                      test_save_path=test_save_path, case=case_name, z_spacing=1, save_png=args.save_png)
        metric_list.append(np.array(metric_i))
        for organ, values in zip(classes, metric_i):
            rows.append([case_name, organ, *values])
        logging.info('idx %d case %s mean_dice %f mean_hd95 %f, mean_jacard %f mean_asd %f' % (i_batch, case_name, np.mean(metric_i, axis=0)[0], np.mean(metric_i, axis=0)[1], np.mean(metric_i, axis=0)[2], np.mean(metric_i, axis=0)[3]))
        if args.max_cases and len(metric_list) >= args.max_cases:
            break
    import csv
    if test_save_path:
        with open(os.path.join(test_save_path, 'case_metrics.csv'), 'w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['case', 'organ', 'dice', 'hd95_grid', 'iou', 'assd_grid'])
            writer.writerows(rows)
    metric_list, overall, valid_counts = summarize_volume_metrics(metric_list, args.num_classes)
    logging.info('Valid per-class metric counts: %s', valid_counts.tolist())
    for i in range(1, args.num_classes):
        logging.info('Mean class (%d) %s mean_dice %f mean_hd95 %f, mean_jacard %f mean_asd %f' % (i, classes[i-1], metric_list[i-1][0], metric_list[i-1][1], metric_list[i-1][2], metric_list[i-1][3]))
    performance = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    mean_jacard = np.mean(metric_list, axis=0)[2]
    mean_asd = np.mean(metric_list, axis=0)[3]
    logging.info('Testing performance in best val model: mean_dice : %f mean_hd95 : %f, mean_jacard : %f mean_asd : %f' % (performance, mean_hd95, mean_jacard, mean_asd))
    return "Testing Finished!"


if __name__ == "__main__":

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_config = {
        'Synapse': {
            'Dataset': Synapse_dataset,
            'volume_path': args.volume_path,
            'list_dir': args.list_dir,
            'num_classes': args.num_classes,
            'z_spacing': 1,
        },
    }
    dataset_name = args.dataset
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.volume_path = dataset_config[dataset_name]['volume_path']
    args.Dataset = dataset_config[dataset_name]['Dataset']
    args.list_dir = dataset_config[dataset_name]['list_dir']
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    args.is_pretrain = True

    # name the same snapshot defined in train script!
    args.exp = args.model_variant + '_' + dataset_name + str(args.img_size)
    snapshot_path = "model_pth/{}/{}".format(args.exp, args.model_variant)
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    snapshot_path += '_' + args.vit_name
    snapshot_path = snapshot_path + '_skip' + str(args.n_skip)
    snapshot_path = snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path
    snapshot_path = snapshot_path + '_' + str(args.max_iterations)[0:2] + 'k' if args.max_iterations != 30000 else snapshot_path
    snapshot_path = snapshot_path + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path

    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    if args.vit_name.find('R50') !=-1:
        config_vit.patches.grid = (int(args.img_size/args.vit_patches_size), int(args.img_size/args.vit_patches_size))

    if args.model_variant == 'PVT-CASCADE':
        net = PVT_CASCADE(n_class=args.num_classes, pretrained=False).cuda()
    else:
        net = TransCASCADE(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()
    #net = PVT_CASCADE(n_class=config_vit.n_classes).cuda()

    from lib.experiment_paths import check_checkpoint
    snapshot = check_checkpoint(args.checkpoint, {'model_variant': args.model_variant, 'img_size': args.img_size, 'num_classes': args.num_classes})
    if args.model_variant == 'TransCASCADE':
        check_checkpoint(snapshot, {'vit_name': args.vit_name, 'n_skip': args.n_skip, 'vit_patches_size': args.vit_patches_size})
    snapshot_path = os.path.dirname(snapshot)
    if args.eval_split == 'test_vol':
        import json
        from pathlib import Path
        config = json.loads((Path(snapshot_path) / 'config.json').read_text(encoding='utf-8'))
        if bool(config.get('smoke_test')) != args.smoke_test:
            raise ValueError('Smoke checkpoint requires --smoke_test; formal checkpoint must not use smoke mode')
        if Path(args.volume_path).resolve() != Path(config['volume_path']).resolve():
            raise ValueError('Test volume path differs from recorded training protocol')
    snapshot_name = snapshot_path.split('/')[-1]

    from datetime import datetime
    if args.smoke_test:
        args.max_cases = args.max_cases or 1
        if not 1 <= args.max_cases < 12:
            raise ValueError('Smoke evaluation requires 1..11 cases')
        if args.output_dir:
            raise ValueError('Smoke evaluation uses its own SMOKE_TEST output directory')
    elif args.max_cases:
        raise ValueError('Limited case evaluation is not a full author-protocol test')
    evaluation_name = ('SMOKE_TEST_' if args.smoke_test else '') + args.eval_split
    test_save_path = args.output_dir or os.path.join(snapshot_path, 'evaluations', evaluation_name + '_' + datetime.now().strftime('%Y%m%d%H%M%S%f'))
    os.makedirs(test_save_path, exist_ok=False)
    from lib.experiment_paths import record
    record(test_save_path, args, phase='test', family='synapse', checkpoint=snapshot)
    from lib.file_load_audit import audit_load
    with audit_load('segmentation_checkpoint', snapshot, purpose='test', strict=True):
        net.load_state_dict(torch.load(snapshot, map_location='cpu'), strict=True)
    logging.basicConfig(filename=os.path.join(test_save_path, "test.log"), level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    if args.smoke_test:
        logging.warning('SMOKE TEST ONLY: limited cases; not a formal metric result')
    logging.info(snapshot_name)

    inference(args, net, test_save_path)


