"""
Minimal HiFiC-style GAN training script on COCO (5k subset) in PyTorch.
- Generator: encoder + quantizer (straight-through rounding) + decoder.
- Discriminator: PatchGAN.
- Loss: L1 + MS-SSIM + adversarial hinge + simple rate penalty on latents.
- Logging: TensorBoard (runs/ folder).

This is a simplified educational implementation; it does not replicate full entropy
models or hyperpriors from the HiFiC paper but follows the GAN + perceptual setup.
"""

import argparse
from dataclasses import dataclass
import os
from typing import Tuple

import piq
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from torch.utils.tensorboard import SummaryWriter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------------------------------------------------------#
# Model components
# -----------------------------------------------------------------------------#


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
            if in_ch != out_ch or stride != 1
            else nn.Identity()
        )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x), inplace=True)


class Generator(nn.Module):
    def __init__(self, latent_ch: int = 192):
        super().__init__()
        self.encoder = nn.Sequential(
            ResidualBlock(3, 64, stride=2),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 192, stride=2),
            ResidualBlock(192, latent_ch, stride=2),  # 16x16 for 256x256 input
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_ch, 192, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(192, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        # Straight-through rounding to mimic quantization
        z_q = (z - z.detach()) + torch.round(z)
        recon = self.decoder(z_q)
        return recon, z_q


class Discriminator(nn.Module):
    """
    PatchGAN-style discriminator that scores local patches.
    """

    def __init__(self, in_ch: int = 3):
        super().__init__()
        ch = [64, 128, 256, 512]
        layers = []
        prev = in_ch
        for c in ch:
            layers.extend(
                [
                    nn.Conv2d(prev, c, 4, stride=2, padding=1),
                    nn.InstanceNorm2d(c, affine=True),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            prev = c
        layers.append(nn.Conv2d(prev, 1, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -----------------------------------------------------------------------------#
# Data
# -----------------------------------------------------------------------------#


def make_coco_loader(image_size: int, batch_size: int, max_samples: int) -> DataLoader:
    """
    Uses COCO 2017 captions split (has 'image' column).
    """
    ds = load_dataset("detection-datasets/coco", split="train").select(range(max_samples))
    transform = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )

    def _transform(example):
        img = example["image"].convert("RGB")
        example["pixel_values"] = transform(img)
        return example

    ds.set_transform(_transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    return loader


# -----------------------------------------------------------------------------#
# Training
# -----------------------------------------------------------------------------#


@dataclass
class TrainConfig:
    image_size: int = 256
    batch_size: int = 8
    epochs: int = 40
    lr: float = 2e-4
    adv_weight: float = 0.1
    l1_weight: float = 1.0
    ms_ssim_weight: float = 1.0
    rate_weight: float = 0.01
    max_samples: int = 5000  # limit COCO subset
    log_dir: str = "runs/hific"
    sample_every: int = 500


def discriminator_hinge_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_scores).mean() + F.relu(1.0 + fake_scores).mean()


def generator_hinge_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    return -fake_scores.mean()


def train(cfg: TrainConfig):
    writer = SummaryWriter(cfg.log_dir)
    gen = Generator().to(DEVICE)
    disc = Discriminator().to(DEVICE)

    g_opt = torch.optim.Adam(gen.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    d_opt = torch.optim.Adam(disc.parameters(), lr=cfg.lr, betas=(0.5, 0.999))

    loader = make_coco_loader(cfg.image_size, cfg.batch_size, cfg.max_samples)

    global_step = 0
    for epoch in range(cfg.epochs):
        for batch in loader:
            imgs = batch["pixel_values"].to(DEVICE)

            # ------------------ Train Discriminator ------------------ #
            with torch.no_grad():
                recon, _ = gen(imgs)
            real_scores = disc(imgs)
            fake_scores = disc(recon)
            d_loss = discriminator_hinge_loss(real_scores, fake_scores)

            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()

            # ------------------ Train Generator ------------------ #
            recon, z_q = gen(imgs)
            fake_scores = disc(recon)
            adv_loss = generator_hinge_loss(fake_scores)
            l1_loss = F.l1_loss(recon, imgs)
            ms_ssim_loss = 1 - piq.multi_scale_ssim(recon, imgs, data_range=1.0)

            # Simple rate penalty: encourage small latents (proxy for entropy)
            rate_loss = torch.mean(torch.abs(z_q))

            g_loss = (
                cfg.adv_weight * adv_loss
                + cfg.l1_weight * l1_loss
                + cfg.ms_ssim_weight * ms_ssim_loss
                + cfg.rate_weight * rate_loss
            )

            g_opt.zero_grad()
            g_loss.backward()
            g_opt.step()

            if global_step % 50 == 0:
                writer.add_scalar("loss/d", d_loss.item(), global_step)
                writer.add_scalar("loss/g", g_loss.item(), global_step)
                writer.add_scalar("loss/adv", adv_loss.item(), global_step)
                writer.add_scalar("loss/l1", l1_loss.item(), global_step)
                writer.add_scalar("loss/ms_ssim", ms_ssim_loss.item(), global_step)
                writer.add_scalar("loss/rate", rate_loss.item(), global_step)

            if global_step % cfg.sample_every == 0:
                with torch.no_grad():
                    grid = make_grid(torch.cat([imgs[:4], recon[:4]], dim=0), nrow=4)
                save_path = f"samples/epoch{epoch:03d}_step{global_step:06d}.png"
                os.makedirs("samples", exist_ok=True)
                save_image(grid, save_path)
                writer.add_image("recon", grid, global_step)

            global_step += 1

        print(
            f"Epoch {epoch+1}/{cfg.epochs} | "
            f"D loss: {d_loss.item():.4f} | G loss: {g_loss.item():.4f} | "
            f"L1: {l1_loss.item():.4f} | MS-SSIM: {1 - ms_ssim_loss.item():.4f}"
        )

    torch.save({"gen": gen.state_dict(), "disc": disc.state_dict()}, "hific_gan_checkpoint.pt")
    writer.close()


def parse_args():
    parser = argparse.ArgumentParser(description="HiFiC-style GAN training on COCO (5k subset).")
    parser.add_argument("--image-size", type=int, default=TrainConfig.image_size)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--adv-weight", type=float, default=TrainConfig.adv_weight)
    parser.add_argument("--l1-weight", type=float, default=TrainConfig.l1_weight)
    parser.add_argument("--ms-ssim-weight", type=float, default=TrainConfig.ms_ssim_weight)
    parser.add_argument("--rate-weight", type=float, default=TrainConfig.rate_weight)
    parser.add_argument("--max-samples", type=int, default=TrainConfig.max_samples)
    parser.add_argument("--log-dir", type=str, default=TrainConfig.log_dir)
    parser.add_argument("--sample-every", type=int, default=TrainConfig.sample_every)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = TrainConfig(
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        adv_weight=args.adv_weight,
        l1_weight=args.l1_weight,
        ms_ssim_weight=args.ms_ssim_weight,
        rate_weight=args.rate_weight,
        max_samples=args.max_samples,
        log_dir=args.log_dir,
        sample_every=args.sample_every,
    )
    train(config)
