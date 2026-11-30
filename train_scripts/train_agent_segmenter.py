"""Train a small binary agent segmenter on seg10k's `train` split, supervised by the free masks
derived from seg.mp4+seg_classes.json (agent_mask() in compose_pixel_trials.py). This segmenter is
later applied to GENERATED rollout video (PERSIST/Oasis), which has no seg.mp4 equivalent -- GT masks
on the real eval set (`eval1`) come directly from agent_mask(), no segmenter needed there.

Deliberately lightweight (tyro CLI + loguru + optional wandb), not the full trainers.BaseTrainer
machinery (EMA/multi-node resume) -- overkill for a small ResNet34-UNet. Uses a plain
accelerate.Accelerator for device/precision handling only, following baselines/finetune_oasis.py's
pattern.

Reads from the cache built by cache_segmenter_frames.py (one .npz per episode, 120 subsampled frames
+ masks each) rather than re-decoding raw video every epoch. Each Dataset item is one full episode's
cached frames (120, H, W, {3,1}); the training loop shuffles episode order each epoch and further
chunks each episode's frames into mini-batches, shuffled, for the actual forward/backward steps.

Usage: python train_scripts/train_agent_segmenter.py [--epochs 10] [--batch-size 24] [...]
"""
import dataclasses
import os
import random
import time
from io import BytesIO

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
import tyro
from accelerate import Accelerator
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader, Dataset

INPUT_H, INPUT_W = 384, 640  # divisible by 32 for the resnet encoder; native frames are 360x640


@dataclasses.dataclass
class Args:
    manifest: str = "dataset_toolkits/manifests/seg10k/segmenter_manifest.csv"
    cache_dir: str = "/data/lsokoudj/seg10k_segmenter_cache"
    output_dir: str = "outputs/agent_segmenter"
    encoder_name: str = "resnet34"
    epochs: int = 10
    batch_size: int = 24
    lr: float = 1e-3
    num_workers: int = 8
    seed: int = 0
    log_every: int = 20
    use_wandb: bool = False
    wandb_project: str = "persist-seg10k"
    wandb_run_name: str = "agent-segmenter-resnet34-unet"


class EpisodeCacheDataset(Dataset):
    """One item = one episode's full cached (frames, masks), shape (120, H, W, {3,1})."""

    def __init__(self, manifest_path, cache_dir, split, augment):
        import pandas as pd
        m = pd.read_csv(manifest_path)
        m = m[m.split == split]
        self.episodes = sorted(m.sha256.unique())
        self.cache_dir = cache_dir
        self.augment = augment

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        sha = self.episodes[idx]
        d = np.load(f"{self.cache_dir}/{sha}.npz")
        rgb = d["rgb"]  # (N, H, W, 3) uint8
        mask = d["mask"]  # (N, H, W) bool
        if self.augment:
            rgb, mask = self._augment(rgb, mask)
        rgb_t = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float() / 255.0  # (N,3,H,W) in [0,1]
        mask_t = torch.from_numpy(mask.copy()).float().unsqueeze(1)  # (N,1,H,W)
        return rgb_t, mask_t

    def _augment(self, rgb, mask):
        # Domain-shift augmentation applied to the WHOLE episode consistently (not per-frame), since
        # the point is to approximate generation artifacts (blur/compression/noise), not create
        # frame-to-frame inconsistency. Geometric ops (flip) apply to both rgb and mask identically;
        # photometric ops (JPEG/color) apply to rgb only, never the label.
        rgb = rgb.copy()
        if random.random() < 0.4:  # JPEG-quality round-trip (compression blockiness)
            quality = random.randint(25, 85)
            for i in range(rgb.shape[0]):
                buf = BytesIO()
                Image.fromarray(rgb[i]).save(buf, format="JPEG", quality=quality)
                rgb[i] = np.array(Image.open(buf).convert("RGB"))
        if random.random() < 0.4:  # mild color jitter (brightness/contrast)
            factor = 0.8 + 0.4 * random.random()
            rgb = np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        if random.random() < 0.5:  # horizontal flip only -- vertical would invert sky orientation
            rgb = rgb[:, :, ::-1, :].copy()
            mask = mask[:, :, ::-1].copy()
        return rgb, mask


def collate_episode(batch):
    (rgb, mask), = batch  # batch_size=1 at the DataLoader level (one episode per item)
    return rgb, mask


def resize_batch(rgb, mask):
    # rgb: (N,3,360,640) -> (N,3,384,640); mask: (N,1,360,640) -> (N,1,384,640)
    rgb = F.interpolate(rgb, size=(INPUT_H, INPUT_W), mode="bilinear", align_corners=False, antialias=True)
    mask = F.interpolate(mask, size=(INPUT_H, INPUT_W), mode="nearest")
    return rgb, mask


def add_noise_and_blur(rgb, train):
    if not train:
        return rgb
    if random.random() < 0.4:
        sigma = random.uniform(0.5, 2.5)
        k = int(2 * round(3 * sigma) + 1)
        rgb = torch.nn.functional.pad(rgb, (k // 2,) * 4, mode="reflect")
        rgb = torch.nn.functional.avg_pool2d(rgb, kernel_size=k, stride=1)  # cheap blur approximation
    if random.random() < 0.3:
        rgb = rgb + torch.randn_like(rgb) * random.uniform(0.01, 0.05)
        rgb = rgb.clamp(0, 1)
    return rgb


def dice_loss(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum((1, 2, 3))
    union = probs.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def iou_score(logits, target, thresh=0.5, eps=1e-6):
    pred = (torch.sigmoid(logits) > thresh).float()
    inter = (pred * target).sum((1, 2, 3))
    union = ((pred + target) > 0).float().sum((1, 2, 3))
    return ((inter + eps) / (union + eps)).mean()


def run_epoch(model, loader, optimizer, accelerator, bce, args, epoch, train):
    model.train(train)
    total_loss, total_iou, n_batches = 0.0, 0.0, 0
    for ep_i, (rgb, mask) in enumerate(loader):
        rgb, mask = resize_batch(rgb, mask)
        n = rgb.shape[0]
        order = torch.randperm(n) if train else torch.arange(n)
        for start in range(0, n, args.batch_size):
            idx = order[start:start + args.batch_size]
            rb, mb = rgb[idx].to(accelerator.device), mask[idx].to(accelerator.device)
            if train:
                rb = add_noise_and_blur(rb, train)
            with torch.set_grad_enabled(train):
                logits = model(rb)
                loss = bce(logits, mb) + dice_loss(logits, mb)
                iou = iou_score(logits.detach(), mb)
            if train:
                optimizer.zero_grad()
                accelerator.backward(loss)
                optimizer.step()
            total_loss += loss.item()
            total_iou += iou.item()
            n_batches += 1
        if train and ep_i % args.log_every == 0:
            logger.info(f"epoch {epoch} episode {ep_i}/{len(loader)} loss={total_loss / max(n_batches,1):.4f} "
                        f"iou={total_iou / max(n_batches,1):.4f}")
    return total_loss / max(n_batches, 1), total_iou / max(n_batches, 1)


def main():
    args = tyro.cli(Args)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    accelerator = Accelerator(mixed_precision="bf16")
    if args.use_wandb and accelerator.is_main_process:
        import wandb
        wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=dataclasses.asdict(args))

    train_ds = EpisodeCacheDataset(args.manifest, args.cache_dir, "segmenter_train", augment=True)
    val_ds = EpisodeCacheDataset(args.manifest, args.cache_dir, "segmenter_val", augment=False)
    logger.info(f"train episodes={len(train_ds)}, val episodes={len(val_ds)}")
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=args.num_workers,
                               collate_fn=collate_episode)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers,
                             collate_fn=collate_episode)

    model = smp.Unet(encoder_name=args.encoder_name, encoder_weights="imagenet", in_channels=3, classes=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    bce = torch.nn.BCEWithLogitsLoss()

    model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)

    best_val_iou = -1.0
    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss, train_iou = run_epoch(model, train_loader, optimizer, accelerator, bce, args, epoch, train=True)
        val_loss, val_iou = run_epoch(model, val_loader, optimizer, accelerator, bce, args, epoch, train=False)
        dt = time.time() - t0
        logger.info(f"=== epoch {epoch}: train_loss={train_loss:.4f} train_iou={train_iou:.4f} "
                    f"val_loss={val_loss:.4f} val_iou={val_iou:.4f} ({dt:.1f}s) ===")
        if args.use_wandb and accelerator.is_main_process:
            import wandb
            wandb.log({"epoch": epoch, "train_loss": train_loss, "train_iou": train_iou,
                       "val_loss": val_loss, "val_iou": val_iou})
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            torch.save({"model": unwrapped.state_dict(), "epoch": epoch, "val_iou": val_iou,
                        "val_loss": val_loss, "encoder_name": args.encoder_name},
                       f"{args.output_dir}/final.pt")
            if val_iou > best_val_iou:
                best_val_iou = val_iou
                torch.save({"model": unwrapped.state_dict(), "epoch": epoch, "val_iou": val_iou,
                            "val_loss": val_loss, "encoder_name": args.encoder_name},
                           f"{args.output_dir}/best.pt")
                logger.info(f"new best val_iou={val_iou:.4f} at epoch {epoch}")

    logger.info(f"done. best_val_iou={best_val_iou:.4f}")


if __name__ == "__main__":
    main()
