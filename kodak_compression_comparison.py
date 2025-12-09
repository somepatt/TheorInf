import io
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import piq
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 256
BATCH_SIZE = 4
NUM_EPOCHS = 50
LEARNING_RATE = 2e-4
VAL_SPLIT = 0.2

# Loss weights
MSE_WEIGHT = 0.4
MS_SSIM_WEIGHT = 0.6

# JPEG qualities to compare
JPEG_QUALITIES = [10, 30, 50, 70, 90]


# ============================================================
# Utility functions
# ============================================================

def psnr_from_mse(mse: float) -> float:
    if mse == 0:
        return float("inf")
    return 10 * math.log10(1.0 / mse)


def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    """
    img: CxHxW, in [0,1]
    """
    img = img.clamp(0, 1)
    np_img = (img.cpu().numpy() * 255.0).astype(np.uint8)
    np_img = np.transpose(np_img, (1, 2, 0))  # HWC
    return Image.fromarray(np_img)


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """
    Return float tensor CxHxW in [0,1]
    """
    arr = np.array(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    arr = np.transpose(arr, (2, 0, 1))  # C,H,W
    return torch.from_numpy(arr)


def bytes_to_bpp(num_bytes: int, height: int, width: int, channels: int = 3) -> float:
    return (num_bytes * 8.0) / (height * width * channels)


# ============================================================
# Dataset
# ============================================================

class KodakDataset(Dataset):
    """
    Loads Kodak test images from HuggingFace and applies spatial transforms.
    """

    def __init__(self, split: str = "train", image_size: int = 256):
        # The dataset has 24 images; we treat them as a small corpus to overfit/compare codecs.
        full_ds = load_dataset("msdkhairi/kodak", split="train")
        self.data = full_ds
        if split not in ("train", "val", "full"):
            raise ValueError("split must be 'train', 'val', or 'full'")

        self.image_size = image_size
        self.train_transforms = transforms.Compose(
            [
                transforms.Resize(image_size + 32),
                transforms.CenterCrop(image_size),
                transforms.RandomHorizontalFlip(),
            ]
        )
        self.eval_transforms = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
            ]
        )
        self.split = split

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        sample = self.data[idx]
        img: Image.Image = sample["image"].convert("RGB")
        if self.split == "train":
            img = self.train_transforms(img)
        else:
            img = self.eval_transforms(img)
        tensor = pil_to_tensor(img)
        return tensor


def make_dataloaders(image_size: int, batch_size: int, val_split: float) -> Tuple[DataLoader, DataLoader, Dataset]:
    base_ds = KodakDataset(split="full", image_size=image_size)
    val_len = max(1, int(len(base_ds) * val_split))
    train_len = len(base_ds) - val_len
    train_subset, val_subset = random_split(base_ds, [train_len, val_len])

    # We need to wrap the subsets to apply the right transforms (train/eval)
    train_ds = torch.utils.data.Subset(KodakDataset(split="train", image_size=image_size), train_subset.indices)
    val_ds = torch.utils.data.Subset(KodakDataset(split="val", image_size=image_size), val_subset.indices)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, val_loader, base_ds


# ============================================================
# Autoencoder model
# ============================================================

class SimpleConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if in_ch != out_ch or stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        skip = self.skip(x)
        return F.relu(out + skip, inplace=True)


class SimpleAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.enc = nn.Sequential(
            SimpleConvBlock(3, 32, stride=2),  # 128x128
            SimpleConvBlock(32, 64, stride=2),  # 64x64
            SimpleConvBlock(64, 128, stride=2),  # 32x32
            SimpleConvBlock(128, 192, stride=2),  # 16x16
        )

        # Decoder
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(192, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        out = self.dec(z)
        return out, z


# ============================================================
# Training
# ============================================================

@dataclass
class TrainConfig:
    num_epochs: int = NUM_EPOCHS
    lr: float = LEARNING_RATE
    mse_weight: float = MSE_WEIGHT
    ms_ssim_weight: float = MS_SSIM_WEIGHT


def train_autoencoder(train_loader: DataLoader, val_loader: DataLoader, cfg: TrainConfig) -> SimpleAutoencoder:
    model = SimpleAutoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    for epoch in range(cfg.num_epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, _ = model(batch)

            mse_loss = F.mse_loss(recon, batch)
            ms_ssim_loss = 1 - piq.multi_scale_ssim(recon, batch, data_range=1.0)
            loss = cfg.mse_weight * mse_loss + cfg.ms_ssim_weight * ms_ssim_loss

            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        with torch.no_grad():
            val_psnr = []
            val_ms_ssim = []
            for batch in val_loader:
                batch = batch.to(DEVICE)
                recon, _ = model(batch)
                mse = F.mse_loss(recon, batch, reduction="mean").item()
                psnr = psnr_from_mse(mse)
                ms_val = piq.multi_scale_ssim(recon, batch, data_range=1.0).item()
                val_psnr.append(psnr)
                val_ms_ssim.append(ms_val)

        print(
            f"[AE] Epoch {epoch + 1}/{cfg.num_epochs} | "
            f"train_loss: {epoch_loss:.4f} | val_PSNR: {np.mean(val_psnr):.2f} | val_MS-SSIM: {np.mean(val_ms_ssim):.4f}"
        )

    return model


# ============================================================
# Compression functions
# ============================================================

def compress_jpeg(pil_img: Image.Image, quality: int) -> Tuple[Image.Image, float]:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, subsampling=0)
    jpeg_bytes = buf.getvalue()
    buf.seek(0)
    recon = Image.open(buf).convert("RGB")
    width, height = recon.size
    bpp = bytes_to_bpp(len(jpeg_bytes), height, width, 3)
    return recon, bpp


def compress_nn(model: SimpleAutoencoder, img_tensor: torch.Tensor) -> Tuple[torch.Tensor, float]:
    model.eval()
    with torch.no_grad():
        x = img_tensor.unsqueeze(0).to(DEVICE)
        x_hat, z = model(x)
        x_hat = x_hat.squeeze(0).cpu()

    pil_recon = tensor_to_pil(x_hat)
    buf = io.BytesIO()
    pil_recon.save(buf, format="PNG")  # simple proxy for bit-cost of reconstruction
    png_bytes = buf.getvalue()
    h, w = img_tensor.shape[1], img_tensor.shape[2]
    bpp = bytes_to_bpp(len(png_bytes), h, w, 3)
    return x_hat, bpp


# ============================================================
# Evaluation
# ============================================================

def evaluate_method_on_dataset(
    dataset: Dataset,
    compress_fn,
    qualities: List[int],
    name: str,
    is_nn: bool = False,
    model: SimpleAutoencoder = None,
) -> Dict[int, Dict[str, float]]:
    print(f"Evaluating {name} ...")
    h, w = IMAGE_SIZE, IMAGE_SIZE
    results: Dict[int, Dict[str, float]] = {}

    for q in qualities:
        psnrs: List[float] = []
        ms_ssims: List[float] = []
        bpps: List[float] = []

        for idx in range(len(dataset)):
            img_tensor = dataset[idx]  # CxHxW, [0,1]
            pil_img = tensor_to_pil(img_tensor)

            if is_nn:
                recon_tensor, bpp = compress_nn(model, img_tensor)
            else:
                recon_pil, bpp = compress_fn(pil_img, q)
                recon_pil = recon_pil.resize((w, h))
                recon_tensor = pil_to_tensor(recon_pil)

            x = img_tensor.unsqueeze(0).to(DEVICE)
            y = recon_tensor.unsqueeze(0).to(DEVICE)

            mse = torch.mean((x - y) ** 2).item()
            psnr = psnr_from_mse(mse)
            ms_ssim_val = piq.multi_scale_ssim(y, x, data_range=1.0).item()

            psnrs.append(psnr)
            ms_ssims.append(ms_ssim_val)
            bpps.append(bpp)

        avg_psnr = float(np.mean(psnrs))
        avg_ms_ssim = float(np.mean(ms_ssims))
        avg_bpp = float(np.mean(bpps))
        print(f"  {name} @ {q}: BPP={avg_bpp:.4f}, PSNR={avg_psnr:.2f}, MS-SSIM={avg_ms_ssim:.4f}")

        results[q] = {"bpp": avg_bpp, "psnr": avg_psnr, "ms_ssim": avg_ms_ssim}

        if is_nn:
            break  # only one operating point

    return results


# ============================================================
# Plotting
# ============================================================

def plot_rd_curves(all_results: Dict[str, Dict[int, Dict[str, float]]]):
    plt.figure()
    for method, res in all_results.items():
        bpps = [res[q]["bpp"] for q in sorted(res.keys())]
        psnrs = [res[q]["psnr"] for q in sorted(res.keys())]
        plt.plot(bpps, psnrs, marker="o", label=method)
    plt.xlabel("Bits per pixel (bpp)")
    plt.ylabel("PSNR (dB)")
    plt.title("Rate-Distortion (PSNR vs BPP) on Kodak")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("rd_psnr_vs_bpp.png", dpi=200)

    plt.figure()
    for method, res in all_results.items():
        bpps = [res[q]["bpp"] for q in sorted(res.keys())]
        ms_ssims = [res[q]["ms_ssim"] for q in sorted(res.keys())]
        plt.plot(bpps, ms_ssims, marker="o", label=method)
    plt.xlabel("Bits per pixel (bpp)")
    plt.ylabel("MS-SSIM")
    plt.title("Rate-Distortion (MS-SSIM vs BPP) on Kodak")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("rd_msssim_vs_bpp.png", dpi=200)
    print("Saved plots: rd_psnr_vs_bpp.png, rd_msssim_vs_bpp.png")


def visualize_random_example(
    dataset: Dataset, model: SimpleAutoencoder, jpeg_qualities: List[int], out_path: str = "sample_compression.png"
):
    """
    Picks a random image from the dataset and saves side-by-side reconstructions for JPEG and NN.
    """
    idx = random.randint(0, len(dataset) - 1)
    img_tensor = dataset[idx]
    pil_orig = tensor_to_pil(img_tensor)

    methods = []

    # JPEGs
    for q in jpeg_qualities:
        recon_pil, bpp = compress_jpeg(pil_orig, q)
        recon_pil = recon_pil.resize(pil_orig.size)
        methods.append((f"JPEG q{q}", recon_pil, bpp))

    # NN
    recon_tensor, bpp_nn = compress_nn(model, img_tensor)
    recon_pil = tensor_to_pil(recon_tensor)
    methods.append(("NN (MSE+MS-SSIM)", recon_pil, bpp_nn))

    cols = len(methods) + 1
    plt.figure(figsize=(3 * cols, 3))
    plt.subplot(1, cols, 1)
    plt.imshow(pil_orig)
    plt.axis("off")
    plt.title("Original")

    for i, (name, pil_im, bpp) in enumerate(methods, start=2):
        plt.subplot(1, cols, i)
        plt.imshow(pil_im)
        plt.axis("off")
        plt.title(f"{name}\nBPP={bpp:.3f}")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved random example comparison to {out_path}")


# ============================================================
# Main
# ============================================================

def main():
    torch.manual_seed(0)
    np.random.seed(0)

    print("Loading Kodak dataset (HuggingFace: msdkhairi/kodak)...")
    train_loader, val_loader, eval_ds = make_dataloaders(IMAGE_SIZE, BATCH_SIZE, VAL_SPLIT)

    print("Training autoencoder with mixed MSE + MS-SSIM loss...")
    cfg = TrainConfig()
    ae_model = train_autoencoder(train_loader, val_loader, cfg)

    all_results: Dict[str, Dict[int, Dict[str, float]]] = {}

    jpeg_results = evaluate_method_on_dataset(
        eval_ds,
        compress_fn=compress_jpeg,
        qualities=JPEG_QUALITIES,
        name="JPEG",
    )
    all_results["JPEG"] = jpeg_results

    nn_results = evaluate_method_on_dataset(
        eval_ds,
        compress_fn=None,
        qualities=[0],  # dummy one-point setting
        name="NeuralNet (MSE+MS-SSIM)",
        is_nn=True,
        model=ae_model,
    )
    all_results["NN"] = nn_results

    plot_rd_curves(all_results)
    visualize_random_example(eval_ds, ae_model, JPEG_QUALITIES, out_path="sample_compression.png")


if __name__ == "__main__":
    main()
