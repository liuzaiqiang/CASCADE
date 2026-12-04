from lib.project_paths import ACDC_ROOT, MODEL_OUTPUT_ROOT
import os
import logging
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.modules.loss import CrossEntropyLoss
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
import random

import numpy as np
from tqdm import tqdm
from medpy.metric import dc,hd95


from utils.utils import DiceLoss, calculate_dice_percase, val_single_volume
from utils.dataset_ACDC import ACDCdataset, RandomGenerator
from test_ACDC import inference
from lib.networks import TransCASCADE, PVT_CASCADE
from lib.cnn_vit_backbone import CONFIGS as CONFIGS_ViT_seg
from utils.polyp_candidate_selection import ArchivedTopN, validate_polyp_topk, save_best_if_improved
from utils.synapse_candidate_selection import should_enter_topk

parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", type=int, default=12, help="batch size")
parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
parser.add_argument("--max_epochs", type=int, default=150)
parser.add_argument("--save_last", type=int, choices=[0, 1], default=1)
parser.add_argument("--img_size", type=int, default=224)
parser.add_argument("--save_path", default=str(MODEL_OUTPUT_ROOT))
parser.add_argument("--n_gpu", type=int, default=1)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--list_dir", default=str(ACDC_ROOT / "lists_ACDC"))
parser.add_argument("--root_dir", default=str(ACDC_ROOT))
parser.add_argument("--volume_path", default=str(ACDC_ROOT / "test"))
parser.add_argument("--z_spacing", type=int, default=10)
parser.add_argument("--num_classes", type=int, default=4)
parser.add_argument('--test_save_dir', default='./predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--seed', type=int,
                    default=2222, help='random seed')
parser.add_argument('--n_skip', type=int,
                    default=3, help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str,
                    default='R50-ViT-B_16', help='select one vit model')
parser.add_argument('--vit_patches_size', type=int,
                    default=16, help='vit_patches_size, default is 16')                    
parser.add_argument('--model_variant', choices=['PVT-CASCADE','TransCASCADE'], default='TransCASCADE')
parser.add_argument('--pretrained_weight', default=None)
parser.add_argument('--acdc_topk_enabled', type=int, choices=[0, 1], default=1)
parser.add_argument('--acdc_topk_size', type=int, default=6)
parser.add_argument('--acdc_topk_dice_threshold', type=float, default=80.0, help='minimum validation Dice in percent [0,100]')
args = parser.parse_args()
validate_polyp_topk(args.acdc_topk_enabled, args.acdc_topk_size, args.acdc_topk_dice_threshold)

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

config_vit = CONFIGS_ViT_seg[args.vit_name]
config_vit.n_classes = args.num_classes
config_vit.n_skip = args.n_skip

args.is_pretrain = True
from lib.experiment_paths import reserve, record
if args.n_gpu != 1 or args.num_classes != 4 or args.img_size % 32:
    raise ValueError("ACDC requires single GPU, four classes, image size divisible by 32")
args.exp = args.model_variant + '_' + str(args.img_size)
snapshot_path = reserve("ACDC", "ACDC", args.model_variant, args.img_size, args.batch_size, args.max_epochs, args.lr, args.seed, args.save_path,
                        encoder='pvt_v2_b2' if args.model_variant == 'PVT-CASCADE' else args.vit_name,
                        n_skip=args.n_skip if args.model_variant == 'TransCASCADE' else None,
                        patch_size=args.vit_patches_size if args.model_variant == 'TransCASCADE' else None)
from lib.project_paths import PVT_WEIGHT
actual_pretrained = args.pretrained_weight or (PVT_WEIGHT if args.model_variant == 'PVT-CASCADE' else config_vit.pretrained_path)
record(snapshot_path, args, family='acdc', pretrained=actual_pretrained, checkpoint=args.checkpoint)
print("RUN_OUTPUT:", snapshot_path, flush=True)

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


if args.checkpoint:
    from lib.file_load_audit import audit_load
    with audit_load('segmentation_checkpoint', args.checkpoint, purpose='training_initialization', strict=True):
        net.load_state_dict(torch.load(args.checkpoint))

train_dataset = ACDCdataset(args.root_dir, args.list_dir, split="train", transform=
                                   transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
print("The length of train set is: {}".format(len(train_dataset)))
Train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
db_val=ACDCdataset(base_dir=args.root_dir, list_dir=args.list_dir, split="valid")
valloader=DataLoader(db_val, batch_size=1, shuffle=False)
# 正式训练不读取测试集。独立 test_ACDC.py 负责最终评估。

if args.n_gpu > 1:
    net = nn.DataParallel(net)

net = net.cuda()
net.train()
ce_loss = CrossEntropyLoss()
dice_loss = DiceLoss(args.num_classes)
save_interval = args.n_skip

iterator = tqdm(range(0, args.max_epochs), ncols=70)
iter_num = 0

Loss = []
Test_Accuracy = []

Best_dcs = -1.0  # 全局best不受Top-N门槛限制
best_epoch = None
acdc_topn = (ArchivedTopN(snapshot_path, args.acdc_topk_size, args.acdc_topk_dice_threshold,
                          'valid', family='acdc', ranking_metric='validation_mean_dice')
             if args.acdc_topk_enabled else None)
print('ACDC_TOPN enabled={} N={} threshold_percent={} retain_evicted=True'.format(
      args.acdc_topk_enabled, args.acdc_topk_size, args.acdc_topk_dice_threshold), flush=True)

logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')

max_iterations = args.max_epochs * len(Train_loader)
base_lr = args.lr
optimizer = optim.AdamW(net.parameters(), lr=base_lr, weight_decay=0.0001)
from lib.experiment_paths import record_model_runtime
record_model_runtime(snapshot_path, net, optimizer=optimizer,
                     loaders={'train': Train_loader, 'valid': valloader},
                     details={'selection_split': 'valid', 'loss': 'four-head CE/Dice'})
#optimizer = optim.SGD(net.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

@torch.no_grad()
def val():
    logging.info("Validation ===>")
    dc_sum=0
    metric_list = 0.0
    net.eval()
    for i, val_sampled_batch in enumerate(valloader):
        val_image_batch, val_label_batch = val_sampled_batch["image"], val_sampled_batch["label"]
        val_image_batch, val_label_batch = val_image_batch.type(torch.FloatTensor), val_label_batch.type(torch.FloatTensor)
        val_image_batch, val_label_batch = val_image_batch.cuda().unsqueeze(1), val_label_batch.cuda().unsqueeze(1)
        p1, p2, p3, p4 = net(val_image_batch)
        val_outputs = p1 + p2 + p3 + p4
        val_outputs = torch.argmax(torch.softmax(val_outputs, dim=1), dim=1).squeeze(0)
        
        dc_sum += np.mean([dc(val_outputs.cpu().numpy() == k, val_label_batch.squeeze().cpu().numpy() == k) for k in range(1, args.num_classes)])
    performance = dc_sum / len(valloader)
    logging.info('Testing performance in val model: mean_dice : %f, best_dice : %f' % (performance, Best_dcs))

    print("val avg_dsc: %f" % (performance))
    return performance 


for epoch in iterator:
    net.train()
    train_loss = 0
    epoch_samples = 0
    for i_batch, sampled_batch in enumerate(Train_loader):
        image_batch, label_batch = sampled_batch["image"], sampled_batch["label"]
        image_batch, label_batch = image_batch.type(torch.FloatTensor), label_batch.type(torch.FloatTensor)
        image_batch, label_batch = image_batch.cuda(), label_batch.cuda()

        p1, p2, p3, p4 = net(image_batch) # forward
            
        outputs = p1 + p2 + p3 + p4 # additive output aggregation
            
        loss_ce1 = ce_loss(p1, label_batch[:].long())
        loss_ce2 = ce_loss(p2, label_batch[:].long())
        loss_ce3 = ce_loss(p3, label_batch[:].long())
        loss_ce4 = ce_loss(p4, label_batch[:].long())
        loss_dice1 = dice_loss(p1, label_batch, softmax=True)
        loss_dice2 = dice_loss(p2, label_batch, softmax=True)
        loss_dice3 = dice_loss(p3, label_batch, softmax=True)
        loss_dice4 = dice_loss(p4, label_batch, softmax=True)
            

        loss_p1 = 0.3 * loss_ce1 + 0.7 * loss_dice1
        loss_p2 = 0.3 * loss_ce2 + 0.7 * loss_dice2
        loss_p3 = 0.3 * loss_ce3 + 0.7 * loss_dice3
        loss_p4 = 0.3 * loss_ce4 + 0.7 * loss_dice4
            
        alpha, beta, gamma, zeta = 1., 1., 1., 1.
        loss = alpha * loss_p1 + beta * loss_p2 + gamma * loss_p3 + zeta * loss_p4 # current setting is for additive aggregation.
           
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        #lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9 # We did not use this
        lr_ = base_lr
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_

        iter_num = iter_num + 1
        if iter_num%20 == 0:
            logging.info('iteration %d : loss : %f lr_: %f' % (iter_num, loss.item(), lr_))
        train_loss += loss.item() * image_batch.shape[0]
        epoch_samples += image_batch.shape[0]
    if not epoch_samples:
        raise RuntimeError('No training samples processed')
    epoch_loss = train_loss / epoch_samples
    Loss.append(epoch_loss)
    logging.info('EPOCH_TRAIN epoch=%d mean_loss=%.8f samples=%d', epoch+1, epoch_loss, epoch_samples)
    logging.info('iteration %d : loss : %f lr_: %f' % (iter_num, loss.item(), lr_))

    
    avg_dcs = val()
        
    avg_dcs = float(avg_dcs)
    save_model_path = os.path.join(snapshot_path, 'best.pth')
    save_checkpoint = lambda path: torch.save(net.state_dict(), path)
    if save_best_if_improved(avg_dcs, Best_dcs, save_checkpoint, save_model_path):
        Best_dcs = float(avg_dcs)
        best_epoch = epoch + 1
        logging.info('ACDC_BEST epoch=%d dice=%.8f author_threshold_exceeded=%s checkpoint=%s',
                     best_epoch, Best_dcs, Best_dcs > 0.8, save_model_path)
        print('ACDC_BEST epoch={} dice={:.8f} author_threshold_exceeded={}'.format(
              best_epoch, Best_dcs, Best_dcs > 0.8), flush=True)
	
        # 不在训练中查看测试集指标。
    if acdc_topn is not None:
        event = acdc_topn.observe(epoch + 1, avg_dcs, epoch_loss,
                                  {'valid': {'mean_dice': avg_dcs, 'count': len(valloader)}},
                                  save_checkpoint)
        if event is not None:
            message = 'ACDC_TOPN_ENTER epoch={} dice={:.8f} rank={} checkpoint={} evicted_but_retained={}'.format(
                epoch + 1, avg_dcs, event['rank_on_entry'], event['checkpoint'], event['evicted_checkpoints'])
            logging.info(message)
            print(message, flush=True)


    if epoch >= args.max_epochs - 1:
        if args.save_last:
            save_model_path = os.path.join(snapshot_path, 'last.pth')
            torch.save(net.state_dict(), save_model_path)
            logging.info("save model to {}".format(save_model_path))
        logging.info('ACDC_FINAL_BEST epoch=%s dice=%.8f author_threshold_exceeded=%s',
                     best_epoch, Best_dcs, Best_dcs > 0.8)
        threshold_met = should_enter_topk(Best_dcs, [], args.acdc_topk_size, args.acdc_topk_dice_threshold)
        message = 'ACDC_TOPN_FINAL enabled={} entries={} threshold_percent={} threshold_met={} best_epoch={} best_dice={:.8f} best_checkpoint=best.pth'.format(
            args.acdc_topk_enabled, len(acdc_topn.board) if acdc_topn is not None else 0,
            args.acdc_topk_dice_threshold, threshold_met, best_epoch, Best_dcs)
        logging.info(message)
        print(message, flush=True)
        iterator.close()
        break
