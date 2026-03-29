"""
Phase 1 — Step 3: Preprocessing & Caching
-------------------------------------------
Reads raw nuScenes images + generated masks, preprocesses them once, and
saves ready-to-train (image, mask) pairs to disk.

Why cache?
  - nuScenes SDK is slow to query at training time (JSON lookups, file I/O)
  - Preprocessing (resize, normalize) done once → training loop is pure tensor ops
  - Cached files are self-contained: no nuScenes SDK needed during training

What this produces:
  <CACHE_DIR>/
    train/
      <token>.npz      ← dict with keys 'image' (3×H×W float32) and 'mask' (H×W uint8)
    val/
      <token>.npz
    train_index.json   ← [{token, npz_path}]
    val_index.json

Usage:
    python step3_preprocess.py

Then verify:
    python step3_preprocess.py --verify
"""

import argparse
import json
import os
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# ── CONFIG ────────────────────────────────────────────────────────────────────
OUTPUT_DIR   = "/data/nuscenes_masks"    # from step 2
CACHE_DIR    = "/data/nuscenes_cache"    # where .npz files are saved
IMG_HEIGHT   = 320
IMG_WIDTH    = 640

# ImageNet mean/std — used for normalization (matches what we'll use in training)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# ─────────────────────────────────────────────────────────────────────────────


# ── IMAGE HELPERS ─────────────────────────────────────────────────────────────

def load_and_resize_image(img_path: str) -> np.ndarray:
    """
    Load a BGR image with OpenCV, convert to RGB, resize to (IMG_HEIGHT, IMG_WIDTH).

    Returns
    -------
    img : np.ndarray  shape (H, W, 3)  dtype uint8  range [0, 255]
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
    return img


def load_and_resize_mask(mask_path: str) -> np.ndarray:
    """
    Load a grayscale mask PNG, resize with NEAREST interpolation (no blurring
    of binary labels), and binarize to 0/1.

    Returns
    -------
    mask : np.ndarray  shape (H, W)  dtype uint8  values {0, 1}
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")
    mask = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.uint8)   # binarize: 0 = non-drivable, 1 = drivable
    return mask


def normalize_image(img: np.ndarray) -> np.ndarray:
    """
    Convert uint8 [0,255] → float32 [0,1] → ImageNet-normalize → channels-first.

    Returns
    -------
    img_tensor : np.ndarray  shape (3, H, W)  dtype float32
    """
    img = img.astype(np.float32) / 255.0        # [0, 1]
    img = (img - MEAN) / STD                    # ImageNet normalize
    img = img.transpose(2, 0, 1)               # HWC → CHW
    return img


# ── CACHING ───────────────────────────────────────────────────────────────────

def cache_split(split: str) -> list:
    """
    Process all samples in a split and save to .npz files.

    Returns
    -------
    index : list of dicts  [{token, npz_path, drivable_pct}]
    """
    index_path = Path(OUTPUT_DIR) / split / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(
            f"index.json not found at {index_path}. "
            f"Run step2_mask_generation.py first."
        )

    with open(index_path) as f:
        raw_index = json.load(f)

    cache_split_dir = Path(CACHE_DIR) / split
    cache_split_dir.mkdir(parents=True, exist_ok=True)

    index     = []
    skipped   = 0
    drivable_pcts = []

    for token, paths in tqdm(raw_index.items(), desc=f"Caching {split}"):
        npz_path = cache_split_dir / f"{token}.npz"

        # Skip already-cached files (allows resuming interrupted runs)
        if npz_path.exists():
            index.append({
                "token"        : token,
                "npz_path"     : str(npz_path),
                "drivable_pct" : None,   # unknown for skipped files
            })
            continue

        try:
            img  = load_and_resize_image(paths["image_path"])
            mask = load_and_resize_mask(paths["mask_path"])

            img_normalized = normalize_image(img)

            drivable_pct = float(mask.mean() * 100)
            drivable_pcts.append(drivable_pct)

            np.savez_compressed(
                str(npz_path),
                image        = img_normalized,   # float32 (3, H, W)
                mask         = mask,             # uint8   (H, W)
            )

            index.append({
                "token"        : token,
                "npz_path"     : str(npz_path),
                "drivable_pct" : round(drivable_pct, 2),
            })

        except Exception as e:
            print(f"\n[WARN] Skipping {token}: {e}")
            skipped += 1

    # Save index for this split
    out_index_path = Path(CACHE_DIR) / f"{split}_index.json"
    with open(out_index_path, "w") as f:
        json.dump(index, f, indent=2)

    # Print class balance stats
    if drivable_pcts:
        arr = np.array(drivable_pcts)
        print(f"\n{split} drivable area stats:")
        print(f"  mean  : {arr.mean():.1f}%")
        print(f"  median: {np.median(arr):.1f}%")
        print(f"  min   : {arr.min():.1f}%")
        print(f"  max   : {arr.max():.1f}%")
        print(f"  → class imbalance ratio (non-driv:driv) ≈ "
              f"{(100 - arr.mean()) / arr.mean():.1f}:1")

    print(f"\n{split}: cached {len(index)} samples, skipped {skipped}")
    print(f"Index saved → {out_index_path}")
    return index


# ── VERIFICATION ──────────────────────────────────────────────────────────────

def verify_cache(split: str, n_samples: int = 5) -> None:
    """
    Load n_samples from the cache and run basic shape/dtype/value checks.
    Also saves a visual overlay for each to <CACHE_DIR>/verify/.
    """
    index_path = Path(CACHE_DIR) / f"{split}_index.json"
    with open(index_path) as f:
        index = json.load(f)

    verify_dir = Path(CACHE_DIR) / "verify"
    verify_dir.mkdir(exist_ok=True)

    print(f"\nVerifying {split} cache ({n_samples} samples)...")

    for entry in index[:n_samples]:
        data  = np.load(entry["npz_path"])
        image = data["image"]   # (3, H, W) float32
        mask  = data["mask"]    # (H, W)    uint8

        # ── Shape checks ─────────────────────────────────────────────────────
        assert image.shape == (3, IMG_HEIGHT, IMG_WIDTH), \
            f"Bad image shape: {image.shape}"
        assert mask.shape  == (IMG_HEIGHT, IMG_WIDTH), \
            f"Bad mask shape: {mask.shape}"

        # ── Dtype checks ─────────────────────────────────────────────────────
        assert image.dtype == np.float32, f"Bad image dtype: {image.dtype}"
        assert mask.dtype  == np.uint8,   f"Bad mask dtype: {mask.dtype}"

        # ── Value checks ─────────────────────────────────────────────────────
        assert set(np.unique(mask)).issubset({0, 1}), \
            f"Mask has unexpected values: {np.unique(mask)}"

        # ── Visual overlay ────────────────────────────────────────────────────
        # De-normalize image for display
        img_display = image.transpose(1, 2, 0)         # CHW → HWC
        img_display = img_display * STD + MEAN         # un-normalize
        img_display = np.clip(img_display * 255, 0, 255).astype(np.uint8)
        img_bgr     = cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR)

        overlay = img_bgr.copy()
        green   = np.zeros_like(img_bgr)
        green[:, :, 1] = mask * 255
        overlay = cv2.addWeighted(img_bgr, 0.7, green, 0.3, 0)

        token    = entry["token"]
        out_path = verify_dir / f"{split}_{token[:8]}_overlay.jpg"
        cv2.imwrite(str(out_path), overlay)

        driv_pct = mask.mean() * 100
        print(f"  {token[:16]}...  image {image.shape}  "
              f"mask {mask.shape}  drivable={driv_pct:.1f}%  OK")

    print(f"\nOverlay images saved → {verify_dir}/")
    print("All checks passed.")


def print_cache_stats() -> None:
    """Print total disk usage of the cache directory."""
    total_bytes = sum(
        f.stat().st_size
        for f in Path(CACHE_DIR).rglob("*.npz")
    )
    print(f"\nCache size: {total_bytes / 1e9:.2f} GB  ({Path(CACHE_DIR)})")


# ── ENTRY POINT ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true",
                        help="Run verification checks on existing cache")
    parser.add_argument("--splits", nargs="+", default=["train", "val"],
                        help="Which splits to process (default: train val)")
    args = parser.parse_args()

    if args.verify:
        for split in args.splits:
            verify_cache(split)
    else:
        for split in args.splits:
            cache_split(split)
        print_cache_stats()
        print("\nDone. Next step: run step4_dataset.py to build the PyTorch Dataset.")


if __name__ == "__main__":
    main()
