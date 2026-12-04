import argparse
import logging
import os
import random
import sys
import time
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms

from utils.dataset_synapse import Synapse_dataset, RandomGenerator
from utils.utils import one_hot_encoder
from utils.utils import DiceLoss
from utils.utils import val_single_volume, test_single_volume
from utils.read_only_evaluation import read_only_evaluation
from utils.synapse_metrics import summarize_volume_metrics
from utils.synapse_candidate_selection import (should_enter_topk, add_topk_entry, candidate_checkpoint_name)
import csv
import json
from pathlib import Path

def evaluation_loader(args):
    dataset = Synapse_dataset(base_dir=args.volume_path, split="test_vol",
                              list_dir=args.list_dir, nclass=args.num_classes)
    if len(dataset) != 12:
        raise ValueError("Expected 12 test_vol cases")
    # 独立随机生成器避免DataLoader迭代消耗训练的全局torch随机序列。
    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1, generator=generator)

def inference(args, model, best_performance):
    loader = evaluation_loader(args)
    metric_list = []
    with read_only_evaluation(model):
        for sample in tqdm(loader):
            result = val_single_volume(sample["image"], sample["label"], model,
                                       classes=args.num_classes, patch_size=[args.img_size]*2,
                                       case=sample["case_name"][0], z_spacing=args.z_spacing)
            metric_list.append(np.asarray(result))
            if args.smoke_test and args.max_valid_cases and len(metric_list) >= args.max_valid_cases:
                break
    if not args.smoke_test and len(metric_list) != 12:
        raise RuntimeError("Incomplete Dice evaluation")
    performance = float(np.mean(metric_list))
    if not np.isfinite(performance):
        raise FloatingPointError("Nonfinite selection Dice")
    logging.info("SYNAPSE_DICE_READ_ONLY cases=%d dice=%.6f previous_best=%.6f state=UNCHANGED",
                 len(metric_list), performance, best_performance)
    return performance

def evaluate_full_metrics(args, model, epoch):
    # 入榜候选专门重新完整推理12个病例；复用独立test_synapse同一个预测/指标函数。
    # 此处没有optimizer对象、没有loss.backward、没有checkpoint重载，也不导出NIfTI/PNG。
    if args.smoke_test:
        raise RuntimeError("Smoke runs cannot produce formal Top-N candidates")
    case_metrics, per_case = [], []
    with read_only_evaluation(model):
        for sample in tqdm(evaluation_loader(args), desc="Top-N full evaluation"):
            case = sample["case_name"][0]
            result = test_single_volume(sample["image"], sample["label"], model,
                                        classes=args.num_classes, patch_size=[args.img_size]*2,
                                        test_save_path=None, case=case, z_spacing=args.z_spacing)
            values = np.asarray(result, dtype=np.float64)
            case_metrics.append(values)
            per_case.append({"case": case, "per_class": values.tolist()})
            logging.info("SYNAPSE_TOPK_CASE epoch=%d case=%s metrics=%s", epoch, case, values.tolist())
    if len(case_metrics) != 12:
        raise RuntimeError("Incomplete full evaluation")
    per_class, mean, count = summarize_volume_metrics(case_metrics, args.num_classes)
    logging.info("SYNAPSE_FULL_READ_ONLY epoch=%d cases=12 dice=%.6f hd95=%.6f iou=%.6f assd=%.6f state=UNCHANGED",
                 epoch, *mean)
    return {"mean_dice": float(mean[0]), "mean_hd95": float(mean[1]),
            "mean_iou": float(mean[2]), "mean_asd": float(mean[3]), "cases": 12,
            "per_class": per_class.tolist(), "per_case": per_case,
            "valid_metric_counts": count.tolist()}

def json_safe(value):
    # JSON标准没有NaN；保存为null，距离未定义的语义仍保留。
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value

def append_csv(path, row):
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)

def save_weights_atomic(model, path):
    # 原子替换只用于本次新建实验目录内的目标文件；避免中断后留下半个pth。
    core = model.module if isinstance(model, nn.DataParallel) else model
    temporary = path.with_suffix(".pth.tmp")
    torch.save(core.state_dict(), temporary)
    os.replace(temporary, path)

def write_board(path, board, args):
    temporary = path.with_suffix(".json.tmp")
    payload = {"selection_split": args.selection_split, "monitor_split": "test_vol", "size": args.synapse_topk_size,
               "dice_threshold_percent": args.synapse_topk_dice_threshold, "selection_metric": args.selection_metric,
               "ranking_split": "train" if args.selection_metric == "loss" else "test_vol", "entries": board}
    temporary.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)

def trainer_synapse(args, model, snapshot_path):
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu

    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train", nclass=args.num_classes,
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)

    #optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)
    from lib.experiment_paths import record_model_runtime
    record_model_runtime(snapshot_path, model, optimizer=optimizer, loaders={'train': trainloader},
                         details={'selection_split': args.selection_split, 'monitor_split': 'test_vol', 'monitor_cases': 12,
                                  'loss': 'sum of four heads: 0.3 CE + 0.7 Dice'})
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    best_performance = -1.0
    best_loss = float('inf')
    candidates = []
    run_dir = Path(snapshot_path)
    full_count = 0
    basic_seconds = full_seconds = 0.0
    if args.synapse_topk_enabled:
        write_board(run_dir / 'synapse_topk_manifest.json', candidates, args)
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        model.train()
        epoch_begin = time.monotonic()
        epoch_loss_sum = 0.0
        epoch_samples = 0
        torch.cuda.reset_peak_memory_stats()
        
        for i_batch, sampled_batch in enumerate(trainloader):
            if args.max_train_batches and i_batch >= args.max_train_batches:
                break
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            
            p1, p2, p3, p4 = model(image_batch) # forward
            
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
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            epoch_loss_sum += loss.item() * image_batch.shape[0]
            epoch_samples += image_batch.shape[0]
            #lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9 # we did not use this
            lr_ = base_lr
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            

            if iter_num % 20 == 0:
                logging.info('iteration %d, epoch %d : loss : %f, lr: %f' % (iter_num, epoch_num, loss.item(), lr_))
                image = image_batch[0, 0:1, :, :]
                image = (image - image.min()) / (image.max() - image.min()).clamp_min(1e-8)
                writer.add_image('train/Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction', outputs[0, ...] * 50, iter_num)
                labs = label_batch[0, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)
     
        
        logging.info('iteration %d, epoch %d : loss : %f, lr: %f' % (iter_num, epoch_num, loss.item(), lr_))
        if not epoch_samples:
            raise RuntimeError('No training samples processed')
        epoch_loss = epoch_loss_sum / epoch_samples
        logging.info('EPOCH_TRAIN epoch=%d mean_loss=%.8f samples=%d seconds=%.3f peak_allocated_mib=%.2f', epoch_num+1, epoch_loss, epoch_samples, time.monotonic()-epoch_begin, torch.cuda.max_memory_allocated()/1048576)
        begin = time.monotonic()
        performance = inference(args, model, best_performance)
        elapsed = time.monotonic() - begin
        basic_seconds += elapsed
        epoch = epoch_num + 1
        append_csv(run_dir / "synapse_epoch_dice.csv", {"epoch": epoch, "mean_dice": performance, "mean_train_loss": epoch_loss, "seconds": elapsed})
        # 与EMCAD参考一致：关闭Top-N仅严格刷新best；开启时仅保留榜单候选，不额外保存best/周期权重。
        if not args.synapse_topk_enabled:
            if (epoch_loss < best_loss if args.selection_metric == 'loss' else performance > best_performance):
                save_weights_atomic(model, run_dir / "best.pth")
                logging.info("Saved best.pth epoch=%d metric=%s dice=%.6f train_loss=%.8f", epoch, args.selection_metric, performance, epoch_loss)
        elif should_enter_topk(performance, candidates, args.synapse_topk_size,
                               args.synapse_topk_dice_threshold, args.selection_metric, epoch_loss):
            begin = time.monotonic()
            metrics = evaluate_full_metrics(args, model, epoch)
            elapsed_full = time.monotonic() - begin
            full_count += 1
            full_seconds += elapsed_full
            if not np.isclose(performance, metrics["mean_dice"], rtol=0, atol=1e-7):
                raise RuntimeError("Dice-only and full evaluation disagree; refusing candidate")
            filename = candidate_checkpoint_name(epoch, metrics["mean_dice"], metrics["mean_hd95"])
            row = {"epoch": epoch, "rank_dice": performance, "rank_loss": epoch_loss, "selection_metric": args.selection_metric, **metrics,
                   "selection_split": args.selection_split, "monitor_split": "test_vol", "volume_path": str(args.volume_path),
                   "list_dir": str(args.list_dir), "checkpoint": filename,
                   "full_seconds": elapsed_full}
            save_weights_atomic(model, run_dir / filename)
            with (run_dir / "synapse_topk_history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(json_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
            append_csv(run_dir / "synapse_topk_history.csv",
                       {key: row[key] for key in ("epoch", "rank_dice", "rank_loss", "selection_metric", "mean_dice", "mean_hd95",
                                                   "mean_iou", "mean_asd", "cases", "checkpoint", "full_seconds")})
            candidates, evicted = add_topk_entry(candidates, row, args.synapse_topk_size, args.selection_metric)
            write_board(run_dir / "synapse_topk_manifest.json", candidates, args)
            for removed in evicted:
                # 只删除本次运行内被动态榜单淘汰的候选文件，历史CSV/JSONL仍保留。
                (run_dir / removed["checkpoint"]).unlink()
                logging.info("Evicted Top-N checkpoint %s", removed["checkpoint"])
            logging.info("Saved Top-N checkpoint %s board_size=%d", filename, len(candidates))
        best_performance = max(best_performance, performance)
        best_loss = min(best_loss, epoch_loss)
        if epoch == max_epoch and args.save_last:
            save_weights_atomic(model, run_dir / 'last.pth')
            logging.info('Saved final last.pth epoch=%d', epoch)

    logging.info("SYNAPSE_EVALUATION_SUMMARY dice_epochs=%d dice_seconds=%.3f full_count=%d full_seconds=%.3f",
                 max_epoch, basic_seconds, full_count, full_seconds)
    writer.close()
    return "Training Finished!"
