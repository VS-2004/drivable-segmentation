"""
Phase 1 — Step 5: Augmentation pipeline
-----------------------------------------
Builds train and val augmentation pipelines using albumentations.

Key constraint: every spatial transform (flip, crop, rotate) must be applied
IDENTICALLY to both the image and the mask. albumentations handles this
automatically when you pass mask= to the transform — that's why we use it
over torchvision transforms.

Augmentation strategy:
  - Spatial  : horizontal flip, random crop, slight rotation
  - Colour   : brightness/contrast, hue/saturation, channel shuffle
  - Weather  : rain simulation, motion blur (important for edge cases)
  - Val      : NO random augments — only deterministic resize (already done)

Install:
    pip install albumentations>=1.3
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transform(height: int = 320, width: int = 640):
    """
    Augmentation pipeline for training.

    Input  : HWC uint8 image + HW uint8 mask
    Output : HWC uint8 image + HW uint8 mask
             (normalization + to-tensor done inside Dataset.__getitem__)

    Note: We do NOT include A.Normalize or ToTensorV2 here because the
    Dataset class handles normalization separately so that de-normalization
    for augmentation is clean and reversible.
    """
    return A.Compose([

        # ── Spatial transforms ────────────────────────────────────────────────
        A.HorizontalFlip(p=0.5),

        # Random crop then resize back — forces model to handle partial views
        A.RandomResizedCrop(
            size=(height, width),
            scale=(0.7, 1.0),       # crop between 70%–100% of area
            ratio=(1.5, 2.0),       # keep wide aspect ratio (driving cam)
            interpolation=1,        # INTER_LINEAR for image
            mask_interpolation=0,   # INTER_NEAREST for mask
            p=0.5,
        ),

        # Slight rotation — simulates camera mounting variance
        A.Rotate(
            limit=5,
            border_mode=0,          # fill with black (safe for road scenes)
            p=0.3,
        ),

        # ── Colour transforms (image only — mask unaffected automatically) ────
        A.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.05,
            p=0.6,
        ),

        # Simulates camera exposure differences between scenes
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),

        # Simulates different lighting (overcast vs bright sun)
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2),

        # ── Weather / sensor noise ────────────────────────────────────────────
        # Rain is a critical edge case — wet roads look like drivable area
        A.RandomRain(
            slant_lower=-5,
            slant_upper=5,
            drop_length=12,
            drop_width=1,
            drop_color=(180, 180, 200),
            blur_value=3,
            brightness_coefficient=0.85,
            rain_type=None,
            p=0.2,
        ),

        # Motion blur — simulates fast vehicle movement
        A.MotionBlur(blur_limit=(3, 7), p=0.2),

        # Gaussian noise — simulates sensor noise in low light
        A.GaussNoise(var_limit=(5.0, 25.0), p=0.2),

        # ── Occlusion simulation ──────────────────────────────────────────────
        # Random rectangular dropout — forces model to handle partial occlusion
        A.CoarseDropout(
            max_holes=4,
            max_height=32,
            max_width=64,
            min_holes=1,
            fill_value=0,
            mask_fill_value=0,      # masked-out regions → non-drivable (safe)
            p=0.15,
        ),

    ])


def get_val_transform(height: int = 320, width: int = 640):
    """
    Validation pipeline — no random augmentation.
    Images are already resized and normalized by step3_preprocess.py,
    so this is effectively a no-op. Included for API consistency with
    the training pipeline.
    """
    return A.Compose([
        # Nothing — cached val images are already at target resolution.
        # If you change IMG_HEIGHT/IMG_WIDTH, add A.Resize here.
    ])


def get_tta_transforms(height: int = 320, width: int = 640) -> list:
    """
    Test-Time Augmentation (TTA) transforms.

    Returns a list of deterministic transforms. During inference, run the
    model on each, average the softmax outputs, then take argmax.

    Typical TTA boosts mIoU by 0.5–1.5 points at no training cost.

    Usage:
        tta_list = get_tta_transforms()
        preds = []
        for t in tta_list:
            aug = t(image=img_hwc)
            pred = model(to_tensor(aug['image']))
            preds.append(pred)
        final = torch.stack(preds).mean(0).argmax(0)
    """
    return [
        A.Compose([]),                              # original
        A.Compose([A.HorizontalFlip(p=1.0)]),       # flipped
        A.Compose([A.RandomBrightnessContrast(      # slightly brighter
            brightness_limit=(0.1, 0.1),
            contrast_limit=0,
            p=1.0
        )]),
        A.Compose([A.RandomBrightnessContrast(      # slightly darker
            brightness_limit=(-0.1, -0.1),
            contrast_limit=0,
            p=1.0
        )]),
    ]


# ── Sanity check ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    import cv2

    print("Testing augmentation pipeline...")

    dummy_img  = np.random.randint(0, 255, (320, 640, 3), dtype=np.uint8)
    dummy_mask = np.random.randint(0, 2,   (320, 640),    dtype=np.uint8)

    train_tf = get_train_transform()
    val_tf   = get_val_transform()

    for name, tf in [("train", train_tf), ("val", val_tf)]:
        out = tf(image=dummy_img, mask=dummy_mask)
        img_out  = out["image"]
        mask_out = out["mask"]

        assert img_out.shape  == (320, 640, 3), f"Bad image shape after {name}: {img_out.shape}"
        assert mask_out.shape == (320, 640),    f"Bad mask shape after {name}: {mask_out.shape}"
        assert set(np.unique(mask_out)).issubset({0, 1}), \
            f"Mask values corrupted after {name}: {np.unique(mask_out)}"

        print(f"  {name}: image {img_out.shape} {img_out.dtype}  "
              f"mask {mask_out.shape} {mask_out.dtype}  OK")

    print("\nAll augmentation checks passed.")
