"""
Load CIFAR-100 from HuggingFace CDN (uoft-cs/cifar100 parquet) and extract frozen
CLIP ViT-B/32 visual embeddings (50,000 train + 10,000 test).
Supports Apple Silicon MPS / CUDA / CPU and incremental chunk checkpointing + resume.

Output:
  data/cifar100_clip_vitb32.pt
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPVisionModelWithProjection

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

# Standard OpenAI CLIP image normalization constants
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def load_parquet_split(filename: str):
    path = hf_hub_download("uoft-cs/cifar100", filename, repo_type="dataset")
    tbl = pq.read_table(path)
    img_col = tbl["img"].to_pylist()
    fine = np.array(tbl["fine_label"].to_pylist(), dtype=np.int64)
    coarse = np.array(tbl["coarse_label"].to_pylist(), dtype=np.int64)

    N = len(img_col)
    imgs = np.empty((N, 3, 32, 32), dtype=np.uint8)
    for i, item in enumerate(img_col):
        im = Image.open(io.BytesIO(item["bytes"])).convert("RGB")
        arr = np.asarray(im, dtype=np.uint8)  # (32, 32, 3)
        imgs[i] = arr.transpose(2, 0, 1)
    return imgs, fine, coarse


@torch.no_grad()
def extract_split(
    model: CLIPVisionModelWithProjection,
    imgs_u8: np.ndarray,
    device: torch.device,
    ckpt_path: Path,
    batch_size: int = 256,
    save_every: int = 10000,
) -> torch.Tensor:
    N = imgs_u8.shape[0]
    done = 0
    embeds = torch.zeros(N, model.config.projection_dim, dtype=torch.float32)

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        done = int(ck["done"])
        embeds[:done] = ck["embeds"][:done]
        print(f"  [Resume] Loaded {done}/{N} embeddings from {ckpt_path.name}", flush=True)
        if done >= N:
            return embeds

    mean = CLIP_MEAN.to(device)
    std = CLIP_STD.to(device)
    use_amp = device.type in ("mps", "cuda")
    t0 = time.perf_counter()
    last_saved = done

    for start in range(done, N, batch_size):
        end = min(start + batch_size, N)
        batch = torch.from_numpy(imgs_u8[start:end]).to(device=device, dtype=torch.float32) / 255.0
        # Resize 32x32 -> 224x224 (bicubic) + CLIP normalize
        pixel_values = F.interpolate(batch, size=(224, 224), mode="bicubic", align_corners=False)
        pixel_values = (pixel_values - mean) / std

        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                out = model(pixel_values=pixel_values).image_embeds
        else:
            out = model(pixel_values=pixel_values).image_embeds

        out = F.normalize(out.float(), dim=-1).cpu()
        embeds[start:end] = out

        if end - last_saved >= save_every or end == N:
            torch.save({"done": end, "embeds": embeds}, ckpt_path)
            last_saved = end
            dt = time.perf_counter() - t0
            rate = (end - done) / max(dt, 1e-6)
            eta = (N - end) / max(rate, 1e-6)
            print(
                f"  [{ckpt_path.stem}] {end:5d}/{N} ({100.0 * end / N:5.1f}%) | {rate:6.1f} img/s | ETA {eta:5.1f}s",
                flush=True,
            )

    return embeds


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "cifar100_clip_vitb32.pt"

    if out_path.exists():
        d = torch.load(out_path, map_location="cpu", weights_only=False)
        print(
            f"[Done] Cached dataset already exists at {out_path}: "
            f"train={tuple(d['train_embeds'].shape)}, test={tuple(d['test_embeds'].shape)}",
            flush=True,
        )
        return

    t0 = time.perf_counter()
    print("[CIFAR-100] Decoding parquet images...", flush=True)
    tr_imgs, tr_fine, tr_coarse = load_parquet_split("cifar100/train-00000-of-00001.parquet")
    te_imgs, te_fine, te_coarse = load_parquet_split("cifar100/test-00000-of-00001.parquet")
    print(f"[CIFAR-100] Decoded 50k train + 10k test in {time.perf_counter() - t0:.1f}s", flush=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"[CLIP] Loading {CLIP_MODEL_ID} on device={device} ...", flush=True)
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL_ID).to(device)
    model.eval()

    tr_ckpt = data_dir / "_tmp_train_clip.pt"
    te_ckpt = data_dir / "_tmp_test_clip.pt"

    print("[CLIP] Extracting 50,000 CIFAR-100 train embeddings ...", flush=True)
    tr_embeds = extract_split(model, tr_imgs, device, tr_ckpt, batch_size=256, save_every=10000)

    print("[CLIP] Extracting 10,000 CIFAR-100 test embeddings ...", flush=True)
    te_embeds = extract_split(model, te_imgs, device, te_ckpt, batch_size=256, save_every=5000)

    # Diagnostic: inspect real CLIP intra-class vs inter-class cosine similarity geometry!
    sample_idx = torch.randperm(te_embeds.shape[0])[:2000]
    se = te_embeds[sample_idx]
    sy = torch.from_numpy(te_fine)[sample_idx]
    sim = se @ se.T
    same_mask = (sy.unsqueeze(0) == sy.unsqueeze(1)) & (~torch.eye(2000, dtype=torch.bool))
    diff_mask = sy.unsqueeze(0) != sy.unsqueeze(1)
    print(
        f"[Geometry] CLIP ViT-B/32 CIFAR-100 cosine sim: "
        f"intra-class mean={sim[same_mask].mean():.3f} (std={sim[same_mask].std():.3f}), "
        f"inter-class mean={sim[diff_mask].mean():.3f} (std={sim[diff_mask].std():.3f})",
        flush=True,
    )

    payload = {
        "backbone": CLIP_MODEL_ID,
        "train_embeds": tr_embeds,
        "train_fine": torch.from_numpy(tr_fine),
        "train_coarse": torch.from_numpy(tr_coarse),
        "test_embeds": te_embeds,
        "test_fine": torch.from_numpy(te_fine),
        "test_coarse": torch.from_numpy(te_coarse),
    }
    torch.save(payload, out_path)
    for p in (tr_ckpt, te_ckpt):
        if p.exists():
            p.unlink()
    print(f"[Saved] {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
