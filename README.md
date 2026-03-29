# Phase 1 — Dataset Pipeline

Complete nuScenes drivable space segmentation data pipeline.

## Setup

```bash
pip install -r requirements.txt
```

## Run order

```bash
# 1. Verify SDK + explore dataset structure
python step1_setup.py

# 2. Generate drivable masks from nuScenes map layer
#    Output: /data/nuscenes_masks/{train,val}/  + index.json per split
python step2_mask_generation.py

# 3. Resize, normalize, cache to .npz
#    Output: /data/nuscenes_cache/{train,val}/  + {train,val}_index.json
python step3_preprocess.py

# 3b. Verify cache (opens overlay images)
python step3_preprocess.py --verify

# 6. Full end-to-end sanity check (runs steps 4+5 internally)
python step6_dataloader.py

# Optional: more workers, larger batch
python step6_dataloader.py --batch_size 16 --workers 8
```

## 📁 Project Structure

drivable_segmentation/
│
├── data/
├── processed/
├── phase1/
│   ├── step1_setup.py
│   ├── step2_mask_generation.py
│   ├── step3_preprocess.py
│   ├── step4_dataset.py
│   ├── step5_augmentations.py
│   ├── step6_dataloader.py
│
├── requirements.txt
└── README.md


## File overview

| File | Role |
|------|------|
| `step1_setup.py`          | nuScenes SDK init, train/val token lists |
| `step2_mask_generation.py`| World→pixel projection, binary mask PNG generation |
| `step3_preprocess.py`     | Resize, normalize, save .npz cache |
| `step4_dataset.py`        | PyTorch Dataset class |
| `step5_augmentations.py`  | albumentations train/val/TTA pipelines |
| `step6_dataloader.py`     | DataLoader build + full sanity check |

## Expected output after step6

```
SANITY CHECK — TRAIN LOADER
  Shape check : image (8, 3, 320, 640)  mask (8, 320, 640)  OK
  Value check : img [-2.11, 2.64]  mask [0, 1]  drivable=22.4%  OK

THROUGHPUT BENCHMARK
  160 samples in 3.2s → 50 samples/sec

ALL CHECKS PASSED — pipeline is ready for training.
```

## Key design decisions

- **Mask resize = INTER_NEAREST** — bilinear on binary labels creates corrupt
  fractional values. Always use nearest-neighbour for masks.
- **Cache on disk** — nuScenes SDK JSON lookups are slow. Caching once means
  the training loop never touches the SDK.
- **Augmentations use albumentations** — spatial transforms apply identically
  to image and mask. torchvision transforms don't support joint image+mask aug.
- **class_weights from metadata** — step6 returns inverse-frequency weights
  ready to pass to CrossEntropyLoss or FocalLoss in Phase 3.
