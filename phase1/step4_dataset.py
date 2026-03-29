"""
Phase 1 — Step 4: PyTorch Dataset class
-----------------------------------------
Reads cached .npz files produced by step3_preprocess.py and returns
(image_tensor, mask_tensor) pairs ready for training.

Design decisions:
  - __getitem__ loads from .npz → no nuScenes SDK dependency at train time
  - Augmentations are injected via a transform argument (built in step5)
  - Returns a dict {image, mask} so the training loop is explicit about keys
  - Binary mask: 0 = non-drivable, 1 = drivable
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, Callable


class DrivableDataset(Dataset):
    """
    PyTorch Dataset for nuScenes drivable area segmentation.

    Args
    ----
    index_path  : path to <split>_index.json produced by step3_preprocess.py
    transform   : albumentations Compose pipeline (optional).
                  Must accept {'image': HWC uint8, 'mask': HW uint8} and
                  return the same keys post-augmentation.
    use_cache   : if True, keeps loaded npz data in RAM (fast but memory-heavy)
                  set False for large datasets

    Returns (per __getitem__)
    -------------------------
    {
      'image' : torch.FloatTensor  (3, H, W)  — normalized CHW
      'mask'  : torch.LongTensor   (H, W)     — binary {0, 1}
      'token' : str                            — nuScenes sample_data token
    }
    """

    # ImageNet stats — must match step3_preprocess.py
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        index_path : str,
        transform  : Optional[Callable] = None,
        use_cache  : bool = False,
    ):
        self.transform  = transform
        self.use_cache  = use_cache
        self._ram_cache = {}

        index_path = Path(index_path)
        if not index_path.exists():
            raise FileNotFoundError(
                f"Index not found: {index_path}\n"
                f"Run step3_preprocess.py first."
            )

        with open(index_path) as f:
            self.index = json.load(f)

        # Filter out any entries whose .npz file is missing
        before = len(self.index)
        self.index = [e for e in self.index if Path(e["npz_path"]).exists()]
        dropped = before - len(self.index)
        if dropped:
            print(f"[DrivableDataset] Dropped {dropped} missing entries.")

        print(f"[DrivableDataset] Loaded index: {len(self.index)} samples  "
              f"(transform={'yes' if transform else 'none'}, "
              f"ram_cache={use_cache})")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        entry = self.index[idx]
        token = entry["token"]

        # ── Load from RAM cache or disk ───────────────────────────────────────
        if self.use_cache and token in self._ram_cache:
            image_chw, mask_hw = self._ram_cache[token]
        else:
            data      = np.load(entry["npz_path"])
            image_chw = data["image"]   # float32 (3, H, W)  normalized
            mask_hw   = data["mask"]    # uint8   (H, W)      values {0,1}

            if self.use_cache:
                self._ram_cache[token] = (image_chw, mask_hw)

        # ── Apply augmentations ───────────────────────────────────────────────
        # albumentations expects HWC uint8 image + HW uint8 mask
        if self.transform is not None:
            image_hwc = self._denormalize(image_chw)   # back to HWC uint8 for augment
            augmented = self.transform(image=image_hwc, mask=mask_hw)
            image_hwc = augmented["image"]
            mask_hw   = augmented["mask"]
            image_chw = self._normalize(image_hwc)     # normalize back to CHW float32

        # ── Convert to tensors ────────────────────────────────────────────────
        image_tensor = torch.from_numpy(image_chw.copy())          # float32 (3,H,W)
        mask_tensor  = torch.from_numpy(mask_hw.astype(np.int64))  # int64   (H,W)

        return {
            "image" : image_tensor,
            "mask"  : mask_tensor,
            "token" : token,
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _denormalize(self, image_chw: np.ndarray) -> np.ndarray:
        """CHW float32 normalized → HWC uint8 [0,255] for albumentations."""
        img = image_chw.transpose(1, 2, 0)              # CHW → HWC
        img = img * self.STD + self.MEAN                # un-normalize
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
        return img

    def _normalize(self, image_hwc: np.ndarray) -> np.ndarray:
        """HWC uint8 → CHW float32 normalized."""
        img = image_hwc.astype(np.float32) / 255.0
        img = (img - self.MEAN) / self.STD
        return img.transpose(2, 0, 1)                   # HWC → CHW

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute class weights for loss functions from drivable_pct metadata.

        Returns tensor([w_nondrivable, w_drivable]) where rarer class gets
        higher weight. Falls back to [1.0, 1.0] if metadata is unavailable.

        Usage:
            weights = dataset.get_class_weights()
            criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        """
        pcts = [e["drivable_pct"] for e in self.index if e.get("drivable_pct")]
        if not pcts:
            print("[DrivableDataset] No drivable_pct metadata — returning equal weights.")
            return torch.tensor([1.0, 1.0])

        mean_driv    = float(np.mean(pcts)) / 100.0    # fraction drivable
        mean_nondriv = 1.0 - mean_driv

        # Inverse-frequency weighting
        w_driv    = 1.0 / (mean_driv    + 1e-6)
        w_nondriv = 1.0 / (mean_nondriv + 1e-6)

        # Normalize so weights sum to 2 (keeps loss scale stable)
        total = w_driv + w_nondriv
        weights = torch.tensor([w_nondriv / total * 2,
                                 w_driv    / total * 2])
        print(f"[DrivableDataset] Class weights: "
              f"non-drivable={weights[0]:.3f}  drivable={weights[1]:.3f}")
        return weights
