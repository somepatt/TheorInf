"""
Evaluate a pretrained compression/autoencoder model from HuggingFace on the Kodak dataset.
Default model: stabilityai/sd-vae-ft-mse (widely available VAE).
Metrics: PSNR and MS-SSIM; bits-per-pixel estimated from latent tensor size.
"""

import argparse
import math
from typing import Tuple

import numpy as np
import piq
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision import transforms
from diffusers import AutoencoderKL

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr_from_mse(mse: float) -> float:
    if mse == 0:
        return float("inf")
    return 10 * math.log10(1.0 / mse)


def make_kodak_loader(image_size: int, batch_size: int) -> Tuple[DataLoader, int, int]:
    ds = load_dataset("msdkhairi/kodak", split="train")
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )

    def _transform(example):
        img = example["image"].convert("RGB")
        example["pixel_values"] = transform(img)
        return example

    ds.set_transform(_transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return loader, image_size, image_size


def load_vae(repo_id: str, subfolder: str = None, revision: str = None) -> AutoencoderKL:
    kwargs = {}
    if subfolder:
        kwargs["subfolder"] = subfolder
    if revision:
        kwargs["revision"] = revision
    vae = AutoencoderKL.from_pretrained(repo_id, **kwargs)
    vae.eval().to(DEVICE)
    return vae


def reconstruct(vae: AutoencoderKL, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # AutoencoderKL expects input in [-1, 1]
    x_in = 2 * x - 1
    with torch.no_grad():
        posterior = vae.encode(x_in).latent_dist
        latents = posterior.sample() * vae.config.scaling_factor
        dec = vae.decode(latents).sample
        recon = (dec / vae.config.scaling_factor + 1) / 2
        recon = torch.clamp(recon, 0.0, 1.0)
    return recon, latents


def evaluate(repo_id: str, batch_size: int, image_size: int, subfolder: str = None, revision: str = None):
    loader, h, w = make_kodak_loader(image_size, batch_size)
    vae = load_vae(repo_id, subfolder=subfolder, revision=revision)

    psnrs = []
    ms_ssims = []
    bpps = []

    for batch in loader:
        x = batch["pixel_values"].to(DEVICE)
        recon, latents = reconstruct(vae, x)

        mse = F.mse_loss(recon, x, reduction="none").mean(dim=[1, 2, 3])
        for i in range(x.size(0)):
            psnr = psnr_from_mse(mse[i].item())
            ms = piq.multi_scale_ssim(recon[i].unsqueeze(0), x[i].unsqueeze(0), data_range=1.0).item()

            # Approximate bpp using 32-bit floats for latent tensor
            num_bits = latents[i].numel() * 32
            bpp = num_bits / (h * w * 3)

            psnrs.append(psnr)
            ms_ssims.append(ms)
            bpps.append(bpp)

    print(
        f"Evaluated {repo_id} on Kodak {h}x{w} | "
        f"BPP (approx): {np.mean(bpps):.4f} | "
        f"PSNR: {np.mean(psnrs):.2f} | MS-SSIM: {np.mean(ms_ssims):.4f}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a pretrained HuggingFace VAE/compression model on the Kodak dataset."
    )
    parser.add_argument("--repo-id", type=str, default="stabilityai/sd-vae-ft-mse", help="HuggingFace repo id")
    parser.add_argument("--subfolder", type=str, default=None, help="Optional subfolder inside the repo")
    parser.add_argument("--revision", type=str, default=None, help="Optional revision (commit/tag)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        repo_id=args.repo_id,
        batch_size=args.batch_size,
        image_size=args.image_size,
        subfolder=args.subfolder,
        revision=args.revision,
    )
