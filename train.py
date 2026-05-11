"""Training script: FixMatch + Adaptive Regularization Loss on CIFAR-10 LT."""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import shutil
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset.cifar import DATASET_GETTERS
from regularization_loss import RegularizationLoss
from utils import AverageMeter, accuracy

logger = logging.getLogger(__name__)
best_acc = 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save_checkpoint(state, is_best, checkpoint, filename="checkpoint.pth.tar"):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(checkpoint, "model_best.pth.tar"))


def set_seed(seed: int, n_gpu: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(seed)


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 7.0 / 16.0,
    last_epoch: int = -1,
) -> LambdaLR:
    def _lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        no_progress = (current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )
        return max(0.0, math.cos(math.pi * num_cycles * no_progress))

    return LambdaLR(optimizer, _lr_lambda, last_epoch)


def interleave(x: torch.Tensor, size: int) -> torch.Tensor:
    s = list(x.shape)
    return x.reshape([-1, size] + s[1:]).transpose(0, 1).reshape([-1] + s[1:])


def de_interleave(x: torch.Tensor, size: int) -> torch.Tensor:
    s = list(x.shape)
    return x.reshape([size, -1] + s[1:]).transpose(0, 1).reshape([-1] + s[1:])


def make_imb_data(max_num: float, class_num: int, gamma: float, imb_type: str) -> List[int]:
    """Return per-class sample counts for a long-tailed or step distribution."""
    if imb_type == "long":
        mu = np.power(1.0 / gamma, 1.0 / (class_num - 1))
        class_num_list = [
            int(max_num / gamma) if i == class_num - 1 else int(max_num * np.power(mu, i))
            for i in range(class_num)
        ]
    elif imb_type == "step":
        class_num_list = [
            int(max_num) if i < class_num // 2 else int(max_num / gamma)
            for i in range(class_num)
        ]
    else:
        raise ValueError(f"Unknown imbalance type: {imb_type!r}")
    logger.info("Samples per class: %s", class_num_list)
    return class_num_list


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FixMatch + Adaptive Regularization Loss (CIFAR-10 LT)"
    )

    # Hardware / IO
    parser.add_argument("--gpu-id", default=0, type=int, help="CUDA_VISIBLE_DEVICES id")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out", default="result", help="output directory")
    parser.add_argument("--resume", default="", type=str, help="checkpoint path to resume from")
    parser.add_argument("--seed", default=None, type=int)
    parser.add_argument("--no-progress", action="store_true", help="disable tqdm progress bar")

    # Dataset
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10"])
    parser.add_argument(
        "--num-labeled", type=int, default=4000,
        help="kept for FixMatch CLI compatibility; the actual per-class counts "
             "are derived from --num_max and --label_ratio.",
    )
    parser.add_argument(
        "--expand-labels", action="store_true",
        help="expand the labeled set so that #labeled >= batch_size * eval_step",
    )
    parser.add_argument("--num_max", type=int, default=1500,
                        help="number of samples in the largest class")
    parser.add_argument("--label_ratio", type=float, default=20.0,
                        help="percentage of labeled data per class")
    parser.add_argument("--imb_ratio", type=float, default=100.0,
                        help="imbalance ratio (largest class : smallest class)")
    parser.add_argument("--imbalancetype", type=str, default="long",
                        choices=["long", "step"],
                        help="long-tailed or step imbalance")

    # Architecture
    parser.add_argument("--arch", default="wideresnet", choices=["wideresnet", "resnext"])

    # Optimisation
    parser.add_argument("--total-steps", default=2 ** 20, type=int)
    parser.add_argument("--eval-step", default=1024, type=int)
    parser.add_argument("--start-epoch", default=0, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--lr", "--learning-rate", default=0.03, type=float)
    parser.add_argument("--warmup", default=0, type=float)
    parser.add_argument("--wdecay", default=5e-4, type=float)
    parser.add_argument("--nesterov", action="store_true", default=True)

    # FixMatch
    parser.add_argument("--use-ema", action="store_true", default=True)
    parser.add_argument("--ema-decay", default=0.999, type=float)
    parser.add_argument("--mu", default=7, type=int,
                        help="unlabeled batch size = mu * batch_size")
    parser.add_argument("--lambda-u", default=1.0, type=float,
                        help="weight of the unlabeled loss")
    parser.add_argument("--T", default=1.0, type=float,
                        help="pseudo-label sharpening temperature")
    parser.add_argument("--threshold", default=0.95, type=float,
                        help="pseudo-label confidence threshold")

    # Regularization Loss
    parser.add_argument(
        "--gamma", default=1.0, type=float,
        help="multiplier of alpha[y] inside the focal exponent. "
             "Matches 'Ours(gamma)' in the paper.",
    )

    # AMP & DDP
    parser.add_argument("--amp", action="store_true",
                        help="use torch.cuda.amp mixed precision")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="for DistributedDataParallel; -1 = single process")

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def create_model(args) -> torch.nn.Module:
    if args.arch == "wideresnet":
        from models import wideresnet as wr
        model = wr.build_wideresnet(
            depth=args.model_depth,
            widen_factor=args.model_width,
            dropout=0,
            num_classes=args.num_classes,
        )
    elif args.arch == "resnext":
        from models import resnext as rx
        model = rx.build_resnext(
            cardinality=args.model_cardinality,
            depth=args.model_depth,
            width=args.model_width,
            num_classes=args.num_classes,
        )
    else:  # pragma: no cover
        raise ValueError(f"Unknown arch: {args.arch}")

    logger.info(
        "Total params: %.2fM",
        sum(p.numel() for p in model.parameters()) / 1e6,
    )
    return model


def main() -> None:
    args = build_parser().parse_args()
    global best_acc

    # ---- Device / DDP ----
    if args.local_rank == -1:
        device = (
            torch.device("cuda", args.gpu_id)
            if torch.cuda.is_available() else torch.device("cpu")
        )
        args.world_size = 1
        args.n_gpu = torch.cuda.device_count()
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend="nccl")
        args.world_size = torch.distributed.get_world_size()
        args.n_gpu = 1
    args.device = device

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if args.local_rank in (-1, 0) else logging.WARN,
    )

    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed: %s, AMP: %s",
        args.local_rank, args.device, args.n_gpu,
        bool(args.local_rank != -1), args.amp,
    )
    logger.info("Args: %s", dict(args._get_kwargs()))

    if args.seed is not None:
        set_seed(args.seed, args.n_gpu)

    if args.local_rank in (-1, 0):
        os.makedirs(args.out, exist_ok=True)
        args.writer = SummaryWriter(args.out)

    # ---- Architecture / dataset config ----
    if args.dataset == "cifar10":
        args.num_classes = 10
        if args.arch == "wideresnet":
            args.model_depth, args.model_width = 28, 2
        elif args.arch == "resnext":
            args.model_cardinality, args.model_depth, args.model_width = 4, 28, 4

    # ---- Class-imbalanced sample counts ----
    if args.local_rank not in (-1, 0):
        torch.distributed.barrier()

    n_samples_per_class = make_imb_data(
        args.num_max, args.num_classes, args.imb_ratio, args.imbalancetype,
    )
    u_samples_per_class = make_imb_data(
        (100.0 - args.label_ratio) / args.label_ratio * args.num_max,
        args.num_classes,
        args.imb_ratio,
        args.imbalancetype,
    )
    imb_ratio_per_class = (
        torch.tensor(n_samples_per_class, dtype=torch.float32)
        / float(n_samples_per_class[0])
    )
    logger.info("IMB_RATIO_PER_CLASS: %s", imb_ratio_per_class.tolist())

    labeled_dataset, unlabeled_dataset, test_dataset = DATASET_GETTERS[args.dataset](
        args, "./data", n_samples_per_class, u_samples_per_class,
    )

    if args.local_rank == 0:
        torch.distributed.barrier()

    # ---- Data loaders ----
    train_sampler = RandomSampler if args.local_rank == -1 else DistributedSampler

    labeled_trainloader = DataLoader(
        labeled_dataset,
        sampler=train_sampler(labeled_dataset),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        drop_last=True,
    )
    unlabeled_trainloader = DataLoader(
        unlabeled_dataset,
        sampler=train_sampler(unlabeled_dataset),
        batch_size=args.batch_size * args.mu,
        num_workers=args.num_workers,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # ---- Model / optimiser ----
    if args.local_rank not in (-1, 0):
        torch.distributed.barrier()
    model = create_model(args)
    if args.local_rank == 0:
        torch.distributed.barrier()

    model.to(args.device)

    no_decay = ["bias", "bn"]
    grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay)],
            "weight_decay": args.wdecay,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = optim.SGD(
        grouped_parameters, lr=args.lr, momentum=0.9, nesterov=args.nesterov,
    )

    args.epochs = math.ceil(args.total_steps / args.eval_step)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup, args.total_steps)

    if args.use_ema:
        from models.ema import ModelEMA
        ema_model = ModelEMA(args, model, args.ema_decay)
    else:
        ema_model = None

    args.start_epoch = 0

    if args.resume:
        logger.info("==> Resuming from checkpoint %s", args.resume)
        assert os.path.isfile(args.resume), f"No checkpoint at: {args.resume}"
        args.out = os.path.dirname(args.resume)
        ckpt = torch.load(args.resume, map_location=args.device)
        best_acc = ckpt["best_acc"]
        args.start_epoch = ckpt["epoch"]
        model.load_state_dict(ckpt["state_dict"])
        if args.use_ema:
            ema_model.ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])

    if args.local_rank != -1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
        )

    # ---- Loss: built ONCE outside the training loop ----
    # alpha = inverse of the per-class imbalance ratio: minority classes get
    # the larger weight.
    alpha = imb_ratio_per_class.flip(dims=(0,)).to(args.device)
    criterion_x = RegularizationLoss(
        alpha=alpha, gamma=args.gamma, reduction="mean",
    ).to(args.device)
    criterion_u = RegularizationLoss(
        alpha=alpha, gamma=args.gamma, reduction="none",
    ).to(args.device)

    logger.info("***** Running training *****")
    logger.info("  Task             = %s@%s", args.dataset, args.num_labeled)
    logger.info("  Num Epochs       = %s", args.epochs)
    logger.info("  Batch size / GPU = %s", args.batch_size)
    logger.info("  Total batch      = %s", args.batch_size * args.world_size)
    logger.info("  Total steps      = %s", args.total_steps)
    logger.info("  Loss             = %s", criterion_x)

    model.zero_grad()
    train(
        args,
        labeled_trainloader,
        unlabeled_trainloader,
        test_loader,
        model,
        optimizer,
        ema_model,
        scheduler,
        criterion_x,
        criterion_u,
    )


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
def train(
    args,
    labeled_trainloader,
    unlabeled_trainloader,
    test_loader,
    model,
    optimizer,
    ema_model,
    scheduler,
    criterion_x: RegularizationLoss,
    criterion_u: RegularizationLoss,
) -> None:
    global best_acc
    test_accs: List[float] = []
    end = time.time()

    # Mixed-precision scaler (torch native; replaces the deprecated apex.amp).
    scaler = GradScaler(enabled=args.amp)

    if args.world_size > 1:
        labeled_epoch = 0
        unlabeled_epoch = 0
        labeled_trainloader.sampler.set_epoch(labeled_epoch)
        unlabeled_trainloader.sampler.set_epoch(unlabeled_epoch)

    labeled_iter = iter(labeled_trainloader)
    unlabeled_iter = iter(unlabeled_trainloader)

    model.train()
    for epoch in range(args.start_epoch, args.epochs):
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        losses_x = AverageMeter()
        losses_u = AverageMeter()
        mask_probs = AverageMeter()

        p_bar = (
            tqdm(range(args.eval_step), disable=args.local_rank not in (-1, 0))
            if not args.no_progress else None
        )

        for batch_idx in range(args.eval_step):
            try:
                inputs_x, targets_x = next(labeled_iter)
            except StopIteration:
                if args.world_size > 1:
                    labeled_epoch += 1
                    labeled_trainloader.sampler.set_epoch(labeled_epoch)
                labeled_iter = iter(labeled_trainloader)
                inputs_x, targets_x = next(labeled_iter)

            try:
                (inputs_u_w, inputs_u_s), _ = next(unlabeled_iter)
            except StopIteration:
                if args.world_size > 1:
                    unlabeled_epoch += 1
                    unlabeled_trainloader.sampler.set_epoch(unlabeled_epoch)
                unlabeled_iter = iter(unlabeled_trainloader)
                (inputs_u_w, inputs_u_s), _ = next(unlabeled_iter)

            data_time.update(time.time() - end)

            batch_size = inputs_x.shape[0]
            inputs = interleave(
                torch.cat((inputs_x, inputs_u_w, inputs_u_s)),
                2 * args.mu + 1,
            ).to(args.device)
            targets_x = targets_x.to(args.device)

            with autocast(enabled=args.amp):
                logits = model(inputs)
                logits = de_interleave(logits, 2 * args.mu + 1)
                logits_x = logits[:batch_size]
                logits_u_w, logits_u_s = logits[batch_size:].chunk(2)
                del logits

                Lx = criterion_x(logits_x, targets_x)

                pseudo_label = torch.softmax(logits_u_w.detach() / args.T, dim=-1)
                max_probs, targets_u = torch.max(pseudo_label, dim=-1)
                mask = max_probs.ge(args.threshold).float()

                Lu = (criterion_u(logits_u_s, targets_u) * mask).mean()
                loss = Lx + args.lambda_u * Lu

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if args.use_ema and ema_model is not None:
                ema_model.update(model)
            model.zero_grad(set_to_none=True)

            losses.update(loss.item())
            losses_x.update(Lx.item())
            losses_u.update(Lu.item())
            mask_probs.update(mask.mean().item())

            batch_time.update(time.time() - end)
            end = time.time()

            if p_bar is not None:
                p_bar.set_description(
                    f"Train Epoch: {epoch + 1}/{args.epochs:4}. "
                    f"Iter: {batch_idx + 1:4}/{args.eval_step:4}. "
                    f"LR: {scheduler.get_last_lr()[0]:.4f}. "
                    f"Data: {data_time.avg:.3f}s. Batch: {batch_time.avg:.3f}s. "
                    f"Loss: {losses.avg:.4f}. Loss_x: {losses_x.avg:.4f}. "
                    f"Loss_u: {losses_u.avg:.4f}. Mask: {mask_probs.avg:.2f}."
                )
                p_bar.update()

        if p_bar is not None:
            p_bar.close()

        test_model = ema_model.ema if (args.use_ema and ema_model is not None) else model

        if args.local_rank in (-1, 0):
            test_loss, test_acc = test(args, test_loader, test_model, epoch)

            args.writer.add_scalar("train/1.train_loss", losses.avg, epoch)
            args.writer.add_scalar("train/2.train_loss_x", losses_x.avg, epoch)
            args.writer.add_scalar("train/3.train_loss_u", losses_u.avg, epoch)
            args.writer.add_scalar("train/4.mask", mask_probs.avg, epoch)
            args.writer.add_scalar("test/1.test_acc", test_acc, epoch)
            args.writer.add_scalar("test/2.test_loss", test_loss, epoch)

            is_best = test_acc > best_acc
            best_acc = max(test_acc, best_acc)

            model_to_save = model.module if hasattr(model, "module") else model
            ema_to_save = None
            if args.use_ema and ema_model is not None:
                ema_to_save = (
                    ema_model.ema.module if hasattr(ema_model.ema, "module") else ema_model.ema
                )
            save_checkpoint(
                {
                    "epoch": epoch + 1,
                    "state_dict": model_to_save.state_dict(),
                    "ema_state_dict": ema_to_save.state_dict() if ema_to_save is not None else None,
                    "acc": test_acc,
                    "best_acc": best_acc,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                is_best,
                args.out,
            )

            test_accs.append(test_acc)
            logger.info("Best top-1 acc: %.2f", best_acc)
            logger.info("Mean top-1 acc (last 20): %.2f\n", float(np.mean(test_accs[-20:])))

    if args.local_rank in (-1, 0):
        args.writer.close()


def test(args, test_loader, model, epoch):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    end = time.time()

    iterator = (
        tqdm(test_loader, disable=args.local_rank not in (-1, 0))
        if not args.no_progress else test_loader
    )

    model.eval()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(iterator):
            data_time.update(time.time() - end)

            inputs = inputs.to(args.device)
            targets = targets.to(args.device)
            outputs = model(inputs)
            loss = F.cross_entropy(outputs, targets)

            prec1, prec5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), inputs.shape[0])
            top1.update(prec1.item(), inputs.shape[0])
            top5.update(prec5.item(), inputs.shape[0])

            batch_time.update(time.time() - end)
            end = time.time()

            if hasattr(iterator, "set_description"):
                iterator.set_description(
                    f"Test Iter: {batch_idx + 1:4}/{len(test_loader):4}. "
                    f"Data: {data_time.avg:.3f}s. Batch: {batch_time.avg:.3f}s. "
                    f"Loss: {losses.avg:.4f}. top1: {top1.avg:.2f}. top5: {top5.avg:.2f}."
                )
        if hasattr(iterator, "close"):
            iterator.close()

    logger.info("top-1 acc: %.2f", top1.avg)
    logger.info("top-5 acc: %.2f", top5.avg)
    return losses.avg, top1.avg


if __name__ == "__main__":
    main()
