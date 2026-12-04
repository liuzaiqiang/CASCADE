from lib.project_paths import POLYP_ROOT, MODEL_OUTPUT_ROOT
import os
import numpy as np
import argparse
from datetime import datetime
import logging

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.modules.loss import CrossEntropyLoss

import matplotlib.pyplot as plt

from lib.networks import PVT_CASCADE
from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, adjust_lr, AvgMeter
from utils.polyp_candidate_selection import PolypTopN, validate_polyp_topk, atomic_checkpoint

        
def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


@torch.no_grad()
def test(model, path, dataset):

    data_path = os.path.join(path, dataset) if opt.polyp_protocol == 'paper' else path
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    model.eval()
    test_loader = test_dataset(image_root, gt_root, opt.img_size)
    num1 = test_loader.size
    DSC = 0.0
    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        res1, res2, res3, res4 = model(image) # forward
        
        
        res = F.upsample(res1 + res2 + res3 + res4, size=gt.shape, mode='bilinear', align_corners=False) # additive aggregation and upsampling
        res = res.sigmoid().data.cpu().numpy().squeeze() # apply sigmoid aggregation for binary segmentation
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        
        # eval Dice
        input = res
        target = np.array(gt)
        N = gt.shape
        smooth = 1
        input_flat = np.reshape(input, (-1))
        target_flat = np.reshape(target, (-1))
        intersection = (input_flat * target_flat)
        dice = (2 * intersection.sum() + smooth) / (input.sum() + target.sum() + smooth)
        dice = '{:.4f}'.format(dice)
        dice = float(dice)
        DSC = DSC + dice

    return DSC / num1, num1

def train(train_loader, model, optimizer, epoch, test_path, model_name = 'PVT-CASCADE'):
    model.train()
    global best
    size_rates = [0.75, 1, 1.25] 
    loss_record = AvgMeter()
    epoch_loss_sum = 0.0
    epoch_samples = 0
    for i, pack in enumerate(train_loader, start=1):
        for rate in size_rates:
            optimizer.zero_grad()
            # ---- data prepare ----
            images, gts = pack
            images = Variable(images).cuda()
            gts = Variable(gts).cuda()
            # ---- rescale ----
            trainsize = int(round(opt.img_size * rate / 32) * 32)
            if rate != 1:
                images = F.upsample(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.upsample(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
            
            # ---- forward ----
            P1, P2, P3, P4= model(images)
            
            # ---- loss function ----
            loss_P1 = structure_loss(P1, gts)
            loss_P2 = structure_loss(P2, gts)
            loss_P3 = structure_loss(P3, gts)
            loss_P4 = structure_loss(P4, gts)
            
            alpha, beta, gamma, zeta = 1., 1., 1., 1. 

            loss = alpha * loss_P1 + beta * loss_P2 + gamma * loss_P3 + zeta * loss_P4 # current setting is for additive aggregation.
            
            # ---- backward ----
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()
            epoch_loss_sum += loss.item() * images.shape[0]
            epoch_samples += images.shape[0]
            # ---- recording loss ----
            if rate == 1:
                loss_record.update(loss.data, opt.batchsize)
                
        # ---- train visualization ----
        if i % 20 == 0 or i == total_step:
            print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                  ' loss: {:0.4f}]'.
                  format(datetime.now(), epoch, opt.epoch, i, total_step,
                         loss_record.show()))
    # save model 
    save_path = (opt.train_save)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if not epoch_samples:
        raise RuntimeError('No training samples processed')
    epoch_loss = epoch_loss_sum / epoch_samples
    logging.info('EPOCH_TRAIN epoch=%d mean_multiscale_loss=%.8f sample_updates=%d', epoch, epoch_loss, epoch_samples)
    if opt.save_last and epoch == opt.epoch:
        torch.save(model.state_dict(), os.path.join(save_path, 'last.pth'))
    # 严格复现作者：paper用五个测试集的逐图Soft Dice选best；不是独立盲测。
    # internal为显式非论文对照协议，仅使用独立val。

    global dict_plot
   
    if (epoch + 1) % 1 == 0:
        total_dice = 0
        total_images = 0
        dataset_metrics = {}
        datasets = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB'] if opt.polyp_protocol == 'paper' else ['validation']
        for dataset in datasets:
            dataset_dice, n_images = test(model, test_path, dataset)
            total_dice += (n_images*dataset_dice)
            total_images += n_images
            dataset_metrics[dataset] = {'soft_dice': float(dataset_dice), 'count': int(n_images)}
            logging.info('epoch: {}, dataset: {}, dice: {}'.format(epoch, dataset, dataset_dice))
            print(dataset, ': ', dataset_dice)
            dict_plot[dataset].append(dataset_dice)
        meandice = total_dice/total_images
        if not np.isfinite(meandice) or not 0 <= meandice <= 1:
            raise ValueError('Invalid Polyp selection Dice: {}'.format(meandice))
        dict_plot['test'].append(meandice)
        print('Selection mean soft Dice ({}): {}'.format(opt.selection_split, meandice))
        logging.info('Selection mean soft Dice (%s): %s', opt.selection_split, meandice)
        if meandice > best:
            logging.info('New best Dice epoch=%d val_dice=%.8f train_loss=%.8f', epoch, meandice, epoch_loss)
            best = max(best, meandice)
            atomic_checkpoint(lambda path: torch.save(model.state_dict(), path), os.path.join(save_path, model_name + '.pth'))
            # Top-N开启时不再额外保存历史best副本，避免绕过榜单容量。
            if polyp_topn is None:
                torch.save(model.state_dict(), save_path +str(epoch)+ '' + model_name + '-best.pth')
        # Top-N仅额外记录训练轨迹；不影响原作者全局best及最终测试，不重复推理。
        if polyp_topn is not None:
            event = polyp_topn.observe(epoch, meandice, epoch_loss, dataset_metrics,
                                       lambda path: torch.save(model.state_dict(), path))
            if event is not None:
                message = 'POLYP_TOPN_ENTER epoch={} dice={:.8f} rank={} checkpoint={} evicted_deleted={}'.format(
                    epoch, meandice, event['rank_on_entry'], event['checkpoint'], event['evicted_checkpoints'])
                print(message, flush=True)
                logging.info(message)
    
if __name__ == '__main__':
    dict_plot = {name: [] for name in ['validation', 'test', 'CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']}
    name = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'test']
    ##################model_name#############################
    model_name = 'PolypPVT-CASCADE'
    ###############################################
    parser = argparse.ArgumentParser()

    parser.add_argument('--epoch', type=int,
                        default=100, help='epoch number')

    parser.add_argument('--lr', type=float,
                        default=1e-4, help='learning rate')

    parser.add_argument('--optimizer', type=str,
                        default='AdamW', help='choosing optimizer AdamW or SGD')

    parser.add_argument('--augmentation',
                        default=False, help='choose to do random flip rotation')

    parser.add_argument('--batchsize', type=int,
                        default=16, help='training batch size')

    parser.add_argument('--img_size', type=int,
                        default=352, help='training dataset size')

    parser.add_argument('--clip', type=float,
                        default=0.5, help='gradient clipping margin')

    parser.add_argument('--decay_rate', type=float,
                        default=0.1, help='decay rate of learning rate')

    parser.add_argument('--decay_epoch', type=int,
                        default=200, help='every n epochs decay learning rate')

    parser.add_argument('--train_path', type=str,
                        default=None,
                        help='path to train dataset')

    parser.add_argument('--val_path', type=str,
                        default=None,
                        help='independent validation split; never pass a test split')

    parser.add_argument('--train_save', type=str,
                        default=str(MODEL_OUTPUT_ROOT))

    parser.add_argument('--dataset_name', default='ColonDB')
    parser.add_argument('--seed', type=int, default=2222)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pretrained_weight', default=None)
    parser.add_argument('--save_last', type=int, choices=[0, 1], default=1)
    parser.add_argument('--polyp_protocol', choices=['internal', 'paper'], default='paper')
    parser.add_argument('--paper_root', default=None, help='Author polyp root containing cascade_polyp_TrainDataset and cascade_polyp_TestDataset')
    parser.add_argument('--polyp_topk_enabled', type=int, choices=[0, 1], default=1)
    parser.add_argument('--polyp_topk_size', type=int, default=6)
    parser.add_argument('--polyp_topk_dice_threshold', type=float, default=0.0, help='minimum selection Dice in percent [0,100]')
    opt = parser.parse_args()
    validate_polyp_topk(opt.polyp_topk_enabled, opt.polyp_topk_size, opt.polyp_topk_dice_threshold)
    from pathlib import Path
    from lib.project_paths import DATA_ROOT
    from lib.polyp_protocol import PAPER_DATASET, inspect_paper_protocol
    from lib.polyp_splits import check_polyp_splits
    if opt.polyp_protocol == 'paper':
        opt.dataset_name = PAPER_DATASET
        opt.paper_root = str(Path(opt.paper_root or DATA_ROOT / 'polyp').expanduser().resolve())
        opt.train_path = str(Path(opt.train_path or Path(opt.paper_root) / 'cascade_polyp_TrainDataset').expanduser().resolve())
        if opt.val_path:
            raise ValueError('Paper protocol uses the full official training pool and five cascade_polyp_TestDataset benchmarks for best selection; use explicit internal mode for independent validation')
        opt.test_path = str(Path(opt.paper_root) / 'cascade_polyp_TestDataset')
        opt.paper_counts = inspect_paper_protocol(opt.train_path, opt.test_path)
        opt.checkpoint_policy = 'author_test_soft_dice'
        opt.selection_split = 'cascade_polyp_TestDataset'
        print('PAPER_PROTOCOL:', opt.paper_counts, 'CHECKPOINT_POLICY:', opt.checkpoint_policy, flush=True)
        print('WARNING: Author protocol reuses test labels for checkpoint selection; results are not independent blind-test estimates.', flush=True)
    else:
        opt.train_path = opt.train_path or str(POLYP_ROOT / opt.dataset_name / 'train')
        opt.val_path = opt.val_path or str(POLYP_ROOT / opt.dataset_name / 'val')
        if Path(opt.val_path).resolve().name.lower() not in ('val', 'valid', 'validation'):
            raise ValueError('Require an independent validation directory')
        check_polyp_splits(opt.train_path, opt.val_path)
        opt.checkpoint_policy = 'validation_dice'
        opt.selection_split = 'val'
        opt.test_path = opt.val_path
    import random
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed_all(opt.seed)
    from lib.experiment_paths import reserve, record
    opt.train_save = os.path.join(reserve('Polyp', opt.dataset_name, 'PVT-CASCADE', opt.img_size, opt.batchsize, opt.epoch, opt.lr, opt.seed, opt.train_save, encoder='pvt_v2_b2', optimizer=opt.optimizer), '')
    from lib.project_paths import PVT_WEIGHT
    record(opt.train_save, opt, family='polyp', pretrained=opt.pretrained_weight or PVT_WEIGHT)
    print('RUN_OUTPUT:', opt.train_save, flush=True)
    logging.basicConfig(filename=os.path.join(opt.train_save, 'train_log_'+model_name+'.log'),
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')

    # ---- build models ----
    #torch.cuda.set_device(2)  # set your gpu device
    model = PVT_CASCADE(pretrained_path=opt.pretrained_weight)
    model.cuda()
    
    best = 0.0 if opt.polyp_protocol == 'paper' else -1.0
    polyp_topn = (PolypTopN(opt.train_save, opt.polyp_topk_size, opt.polyp_topk_dice_threshold, opt.selection_split)
                  if opt.polyp_topk_enabled else None)
    print('POLYP_TOPN enabled={} N={} threshold_percent={} retain_evicted=False'.format(
          opt.polyp_topk_enabled, opt.polyp_topk_size, opt.polyp_topk_dice_threshold), flush=True)

    params = model.parameters()

    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(params, opt.lr, weight_decay=1e-4, momentum=0.9)

    print(optimizer)
    image_root = '{}/images/'.format(opt.train_path)
    gt_root = '{}/masks/'.format(opt.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.img_size,
                              augmentation=opt.augmentation, num_workers=opt.num_workers)
    total_step = len(train_loader)
    from lib.experiment_paths import record_model_runtime
    record_model_runtime(opt.train_save, model, optimizer=optimizer, loaders={'train': train_loader},
                         details={'selection_split': opt.selection_split, 'checkpoint_policy': opt.checkpoint_policy, 'training_scales': [0.75, 1.0, 1.25],
                                  'model_variant': 'PVT-CASCADE'})

    print("#" * 20, "Start Training", "#" * 20)

    for epoch in range(1, opt.epoch + 1):
        adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        train(train_loader, model, optimizer, epoch, opt.test_path, model_name = model_name)
    
