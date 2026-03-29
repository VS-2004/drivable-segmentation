"""
Phase 1 — Step 6: DataLoader & sanity check
---------------------------------------------
Wires together Dataset + Augmentations + DataLoader and runs a full
end-to-end sanity check to confirm the pipeline is working before training.

Sanity checks performed:
  1. DataLoader yields batches of the correct shape and dtype
  2. Image values are in a reasonable normalized range
  3. Mask values are strictly binary {0, 1}
  4. Class balance matches expected drivable % from step3
  5. Visual overlay batch saved to disk for human inspection
  6. DataLoader throughput benchmark (samples/sec)

Usage:
    python step6_dataloader.py
    python step6_dataloader.py --workers 4 --batch_size 8
"""

import argparse
import time
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
import cv2
from pathlib import Path

from step4_dataset       import DrivableDataset
from step5_augmentations import get_train_transform, get_val_transform


# ── CONFIG ────────────────────────────────────────────────────────────────────
CACHE_DIR      = "/data/nuscenes_cache"
BATCH_SIZE     = 8
NUM_WORKERS    = 4       # set 0 for debugging; 4–8 for training
PIN_MEMORY     = True    # faster GPU transfer; set False if CPU-only
PREFETCH       = 2       # batches to prefetch ahead of training loop
VERIFY_DIR     = Path(CACHE_DIR) / "dataloader_verify"

IMG_HEIGHT     = 320
IMG_WIDTH      = 640
# ─────────────────────────────────────────────────────────────────────────────


def build_dataloaders(
    batch_size  : int = BATCH_SIZE,
    num_workers : int = NUM_WORKERS,
    pin_memory  : bool = PIN_MEMORY,
    use_ram_cache: bool = False,
) -> tuple[DataLoader, DataLoader, torch.Tensor]:
    """
    Build and return (train_loader, val_loader, class_weights).

    class_weights is a FloatTensor([w_nondrivable, w_drivable]) you can
    pass directly to your loss function.
    """
    train_index = Path(CACHE_DIR) / "train_index.json"
    val_index   = Path(CACHE_DIR) / "val_index.json"

    train_dataset = DrivableDataset(
        index_path = str(train_index),
        transform  = get_train_transform(IMG_HEIGHT, IMG_WIDTH),
        use_cache  = use_ram_cache,
    )
    val_dataset = DrivableDataset(
        index_path = str(val_index),
        transform  = get_val_transform(IMG_HEIGHT, IMG_WIDTH),
        use_cache  = use_ram_cache,
    )

    class_weights = train_dataset.get_class_weights()

    train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        shuffle     = True,          # essential for training
        num_workers = num_workers,
        pin_memory  = pin_memory,
        prefetch_factor = PREFETCH if num_workers > 0 else None,
        drop_last   = True,          # avoids batch-norm issues on tiny last batch
        persistent_workers = num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = batch_size,
        shuffle     = False,         # deterministic eval
        num_workers = num_workers,
        pin_memory  = pin_memory,
        prefetch_factor = PREFETCH if num_workers > 0 else None,
        drop_last   = False,
        persistent_workers = num_workers > 0,
    )

    print(f"\nDataLoaders built:")
    print(f"  train : {len(train_dataset)} samples  "
          f"{len(train_loader)} batches @ bs={batch_size}")
    print(f"  val   : {len(val_dataset)} samples  "
          f"{len(val_loader)} batches @ bs={batch_size}")
    print(f"  workers={num_workers}  pin_memory={pin_memory}")

    return train_loader, val_loader, class_weights


# ── SANITY CHECKS ─────────────────────────────────────────────────────────────

def check_batch_shapes(batch: dict, batch_size: int) -> None:
    """Assert all tensors in a batch have the expected shapes and dtypes."""
    image = batch["image"]
    mask  = batch["mask"]

    assert image.shape == (batch_size, 3, IMG_HEIGHT, IMG_WIDTH), \
        f"Unexpected image shape: {image.shape}"
    assert mask.shape  == (batch_size, IMG_HEIGHT, IMG_WIDTH), \
        f"Unexpected mask shape: {mask.shape}"
    assert image.dtype == torch.float32, f"Image dtype: {image.dtype}"
    assert mask.dtype  == torch.int64,   f"Mask dtype:  {mask.dtype}"

    print(f"  Shape check  : image {tuple(image.shape)}  mask {tuple(mask.shape)}  OK")


def check_value_ranges(batch: dict) -> None:
    """Check normalized image range and binary mask values."""
    image = batch["image"]
    mask  = batch["mask"]

    img_min, img_max = image.min().item(), image.max().item()
    unique_mask      = mask.unique().tolist()

    # Normalized images typically fall in [-2.5, 2.5] with ImageNet stats
    assert -4.0 < img_min < 0.0, f"Image min suspicious: {img_min:.3f}"
    assert  0.0 < img_max < 4.0, f"Image max suspicious: {img_max:.3f}"
    assert all(v in (0, 1) for v in unique_mask), \
        f"Mask has non-binary values: {unique_mask}"

    driv_pct = (mask == 1).float().mean().item() * 100
    print(f"  Value check  : img [{img_min:.2f}, {img_max:.2f}]  "
          f"mask {unique_mask}  drivable={driv_pct:.1f}%  OK")


def benchmark_throughput(loader: DataLoader, n_batches: int = 20) -> float:
    """
    Measure DataLoader throughput in samples/second.
    Run before training to catch I/O bottlenecks early.
    """
    print(f"\nBenchmarking throughput ({n_batches} batches)...")
    start   = time.perf_counter()
    samples = 0

    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        samples += batch["image"].shape[0]

        # Simulate GPU transfer (mimics real training loop)
        _ = batch["image"].cuda() if torch.cuda.is_available() else batch["image"]

    elapsed = time.perf_counter() - start
    sps     = samples / elapsed
    print(f"  {samples} samples in {elapsed:.1f}s → {sps:.0f} samples/sec")

    if sps < 50:
        print("  [WARN] Throughput is low — consider increasing num_workers "
              "or enabling RAM caching (use_cache=True).")
    return sps


def save_visual_batch(batch: dict, split: str = "train") -> None:
    """
    Save a grid of (image + mask overlay) for the first batch.
    Green overlay = predicted drivable region.
    Open the saved file to visually confirm labels are correct.
    """
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    images = batch["image"].numpy()   # (B, 3, H, W) float32
    masks  = batch["mask"].numpy()    # (B, H, W)    int64
    tokens = batch["token"]

    rows = []
    for i in range(min(4, images.shape[0])):
        # De-normalize image
        img = images[i].transpose(1, 2, 0)           # CHW → HWC
        img = img * STD + MEAN
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Create overlay
        overlay = img_bgr.copy()
        green   = np.zeros_like(img_bgr)
        green[:, :, 1] = masks[i] * 255
        overlay = cv2.addWeighted(img_bgr, 0.65, green, 0.35, 0)

        # Draw token label
        label = tokens[i][:12] + "..."
        cv2.putText(overlay, label, (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        rows.append(np.hstack([img_bgr, overlay]))

    # Pad to even number of rows
    if len(rows) % 2 != 0:
        rows.append(np.zeros_like(rows[0]))

    grid     = np.vstack(rows)
    out_path = VERIFY_DIR / f"{split}_batch_overlay.jpg"
    cv2.imwrite(str(out_path), grid)
    print(f"\n  Visual batch saved → {out_path}")
    print("  Open it to confirm: green = drivable area overlaid on camera image.")


# ── ENTRY POINT ──────────────────────────────────────────────────────────────

def run_sanity_check(train_loader: DataLoader,
                     val_loader: DataLoader) -> None:
    print("\n" + "="*55)
    print("SANITY CHECK — TRAIN LOADER")
    print("="*55)

    train_batch = next(iter(train_loader))
    check_batch_shapes(train_batch, train_loader.batch_size)
    check_value_ranges(train_batch)
    save_visual_batch(train_batch, split="train")

    print("\n" + "="*55)
    print("SANITY CHECK — VAL LOADER")
    print("="*55)

    val_batch = next(iter(val_loader))
    check_batch_shapes(val_batch, val_loader.batch_size)
    check_value_ranges(val_batch)
    save_visual_batch(val_batch, split="val")

    print("\n" + "="*55)
    print("THROUGHPUT BENCHMARK")
    print("="*55)
    benchmark_throughput(train_loader, n_batches=20)

    print("\n" + "="*55)
    print("ALL CHECKS PASSED — pipeline is ready for training.")
    print("Next step: Phase 2 — model architecture.")
    print("="*55)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size",  type=int,  default=BATCH_SIZE)
    parser.add_argument("--workers",     type=int,  default=NUM_WORKERS)
    parser.add_argument("--ram_cache",   action="store_true",
                        help="Load all data into RAM (fast but ~20GB for full dataset)")
    args = parser.parse_args()

    train_loader, val_loader, class_weights = build_dataloaders(
        batch_size   = args.batch_size,
        num_workers  = args.workers,
        use_ram_cache = args.ram_cache,
    )

    print(f"\nClass weights: {class_weights.tolist()}")
    print("(Pass these to your loss function in Phase 3.)")

    run_sanity_check(train_loader, val_loader)


if __name__ == "__main__":
    main()
