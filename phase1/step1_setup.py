"""
Phase 1 — Step 1: nuScenes SDK setup
--------------------------------------
Run this first to verify your installation and explore the dataset structure.

Install:
    pip install nuscenes-devkit opencv-python numpy tqdm

Dataset download:
    https://www.nuscenes.org/nuscenes#download
    Use the "Mini" split (4GB) for development, full "trainval" for training.
"""

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
import numpy as np
import os

# ── CONFIG ────────────────────────────────────────────────────────────────────
NUSCENES_ROOT = "/data/nuscenes"   # path to your downloaded dataset
VERSION       = "v1.0-mini"        # use "v1.0-trainval" for full dataset
# ─────────────────────────────────────────────────────────────────────────────


def load_nuscenes(root: str = NUSCENES_ROOT, version: str = VERSION) -> NuScenes:
    """Load the nuScenes object. Verbose=True shows dataset stats on init."""
    print(f"Loading nuScenes {version} from {root} ...")
    nusc = NuScenes(version=version, dataroot=root, verbose=True)
    return nusc


def explore_dataset(nusc: NuScenes) -> None:
    """Print a quick summary of what's in the dataset."""
    print(f"\n{'='*50}")
    print(f"Scenes  : {len(nusc.scene)}")
    print(f"Samples : {len(nusc.sample)}")
    print(f"Cameras : CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT,")
    print(f"          CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT")

    # Show one sample record to understand the data structure
    sample = nusc.sample[0]
    print(f"\nExample sample token : {sample['token']}")
    print(f"Camera sensors       : {list(sample['data'].keys())}")

    # Show where the camera image lives on disk
    cam_token = sample["data"]["CAM_FRONT"]
    cam_data  = nusc.get("sample_data", cam_token)
    img_path  = os.path.join(nusc.dataroot, cam_data["filename"])
    print(f"\nCAM_FRONT image path : {img_path}")
    print(f"Image exists on disk : {os.path.exists(img_path)}")


def get_train_val_scenes(version: str = VERSION):
    """
    Return train/val scene name lists.
    For v1.0-mini both splits are the same 10 scenes — fine for dev.
    For v1.0-trainval you get ~700 train / ~80 val scenes.
    """
    splits = create_splits_scenes()
    if "mini" in version:
        train_scenes = splits["mini_train"]
        val_scenes   = splits["mini_val"]
    else:
        train_scenes = splits["train"]
        val_scenes   = splits["val"]

    print(f"\nTrain scenes : {len(train_scenes)}")
    print(f"Val   scenes : {len(val_scenes)}")
    return train_scenes, val_scenes


def get_all_cam_front_tokens(nusc: NuScenes, scene_names: list) -> list:
    """
    Collect all CAM_FRONT sample_data tokens for the given scene names.
    Each token identifies one (image, pose, calibration) triplet.
    """
    tokens = []
    scene_name_set = set(scene_names)

    for scene in nusc.scene:
        if scene["name"] not in scene_name_set:
            continue

        # Walk the linked list of samples in this scene
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample      = nusc.get("sample", sample_token)
            cam_token   = sample["data"]["CAM_FRONT"]
            tokens.append(cam_token)
            sample_token = sample["next"]  # empty string at last sample

    return tokens


if __name__ == "__main__":
    nusc = load_nuscenes()
    explore_dataset(nusc)
    train_scenes, val_scenes = get_train_val_scenes()
    train_tokens = get_all_cam_front_tokens(nusc, train_scenes)
    val_tokens   = get_all_cam_front_tokens(nusc, val_scenes)
    print(f"\nTotal CAM_FRONT tokens — train: {len(train_tokens)}, val: {len(val_tokens)}")
