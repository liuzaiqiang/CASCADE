from lib.project_paths import SYNAPSE_ROOT
import argparse
import logging
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn

from lib.networks import TransCASCADE, PVT_CASCADE
from lib.cnn_vit_backbone import CONFIGS as CONFIGS_ViT_seg
from trainer import trainer_synapse


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default=str(SYNAPSE_ROOT / 'train_npz'), help='root dir for data')
parser.add_argument('--volume_path', type=str,
                    default=str(SYNAPSE_ROOT / 'test_vol_h5'), help='root dir for validation volume data')
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--list_dir', type=str,
                    default=str(SYNAPSE_ROOT / 'lists' / 'lists_Synapse'), help='list dir')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int,
                    default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=24, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.0001,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=224, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=2222, help='random seed')
parser.add_argument('--n_skip', type=int,
                    default=3, help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str,
                    default='R50-ViT-B_16', help='select one vit model')
parser.add_argument('--vit_patches_size', type=int,
                    default=16, help='vit_patches_size, default is 16')
parser.add_argument('--model_variant', choices=['PVT-CASCADE', 'TransCASCADE'], default='PVT-CASCADE')
parser.add_argument('--pretrained_weight', default=None)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--output_dir', default=None)
from utils.synapse_candidate_selection import validate_topk_config
parser.add_argument('--synapse_topk_enabled', type=int, choices=[0, 1], default=1)
parser.add_argument('--synapse_topk_size', '--top_n', dest='synapse_topk_size', type=int, default=6)
parser.add_argument('--synapse_topk_dice_threshold', type=float, default=0.0, help='Dice percentage [0,100]')
parser.add_argument('--selection_metric', choices=['dice', 'loss'], default='dice', help='dice: test_vol Dice; loss: training epoch mean loss')
parser.add_argument('--save_last', type=int, choices=[0, 1], default=1)
parser.add_argument('--max_train_batches', type=int, default=0)
parser.add_argument('--max_valid_cases', type=int, default=0)
parser.add_argument('--smoke_test', action='store_true')
args = parser.parse_args()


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
    
    
    dataset_name = args.dataset
    dataset_config = {
        'Synapse': {
            'root_path': args.root_path,
            'volume_path': args.volume_path,
            'list_dir': args.list_dir,
            'num_classes': args.num_classes,
            'z_spacing': 1,
        },
    }
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.root_path = dataset_config[dataset_name]['root_path']
    args.volume_path = dataset_config[dataset_name]['volume_path']
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    args.list_dir = dataset_config[dataset_name]['list_dir']
    from lib.synapse_splits import check_splits
    print('Patient splits:', check_splits(args.list_dir, args.root_path, args.volume_path))
    # 原作者协议：18个病例训练，12个test_vol病例逐轮评价并选best；不另拆验证集。
    args.selection_split = 'train' if args.selection_metric == 'loss' else 'test_vol'
    args.monitor_split = 'test_vol'
    args.selection_protocol = ('train_loss_selection_test_vol_monitor' if args.selection_metric == 'loss' else 'author_18_train_12_test_reused_for_selection')
    args.is_pretrain = True
    args.exp = args.model_variant + '_' + dataset_name + str(args.img_size)
    from lib.experiment_paths import reserve, record
    if args.num_classes != 9 or args.img_size % 32:
        raise ValueError("Synapse requires nine classes and size divisible by 32")
    validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size, args.synapse_topk_dice_threshold, args.selection_metric)
    if (args.max_train_batches or args.max_valid_cases) and not args.smoke_test:
        raise ValueError("Batch/case limits require --smoke_test")
    if args.n_gpu != 1:
        raise ValueError("Multi-GPU reproduction not yet verified; use n_gpu=1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this legacy trainer")
    if args.smoke_test:
        # 有限病例冒烟不允许产生正式榜单候选，实际配置写入config.json。
        args.synapse_topk_enabled = 0
        args.max_epochs = 1
        args.max_train_batches = args.max_train_batches or 2
        args.max_valid_cases = args.max_valid_cases or 1
    snapshot_path = reserve("SMOKE_TEST" if args.smoke_test else "Synapse", "Synapse",
                            args.model_variant, args.img_size, args.batch_size, args.max_epochs,
                            args.base_lr, args.seed, args.output_dir,
                            encoder='pvt_v2_b2' if args.model_variant == 'PVT-CASCADE' else args.vit_name,
                            n_skip=args.n_skip if args.model_variant == 'TransCASCADE' else None,
                            patch_size=args.vit_patches_size if args.model_variant == 'TransCASCADE' else None)
    from lib.project_paths import PVT_WEIGHT
    actual_pretrained = args.pretrained_weight or (PVT_WEIGHT if args.model_variant == 'PVT-CASCADE' else CONFIGS_ViT_seg[args.vit_name].pretrained_path)
    record(snapshot_path, args, family='synapse', pretrained=actual_pretrained)
    print("RUN_OUTPUT:", snapshot_path, flush=True)
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    if args.vit_name.find('R50') != -1:
        config_vit.patches.grid = (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))
    if args.model_variant == 'PVT-CASCADE':
        net = PVT_CASCADE(n_class=args.num_classes, pretrained_path=args.pretrained_weight).cuda()
    else:
        net = TransCASCADE(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()
        from lib.file_load_audit import audit_load
        with audit_load('encoder_pretrained', actual_pretrained, encoder=args.vit_name, loader='ViT load_from'):
            with np.load(args.pretrained_weight or config_vit.pretrained_path, allow_pickle=False) as weights:
                net.load_from(weights=weights)
    #net = PVT_CASCADE(n_class=config_vit.n_classes).cuda() # model initialization for PVT-CASCADE. comment above two lines if use PVT-CASCADE

    trainer = {'Synapse': trainer_synapse,}
    trainer[dataset_name](args, net, snapshot_path)
