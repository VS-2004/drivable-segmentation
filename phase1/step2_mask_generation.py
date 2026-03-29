"""
Phase 1 — Step 2: Drivable mask generation
--------------------------------------------
Renders the nuScenes 'drivable_area' map layer into a per-pixel binary mask
aligned with the CAM_FRONT image.

How it works:
  1. Load the NuScenesMap for the scene's map location.
  2. Get the ego-vehicle pose at the sample timestamp.
  3. Query drivable_area polygons within a patch around the ego position.
  4. Project those world-frame polygons → image pixel coordinates using the
     camera's extrinsic (ego→camera) and intrinsic (camera→pixel) matrices.
  5. Fill the projected polygons onto a blank mask canvas.

Output:  uint8 mask  (H×W),  0 = non-drivable,  255 = drivable

Usage:
    python step2_mask_generation.py
    → writes masks to  <OUTPUT_DIR>/<split>/<token>.png
"""

import os
import json
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from pyquaternion import Quaternion

from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.utils.splits import create_splits_scenes

# ── CONFIG ────────────────────────────────────────────────────────────────────
NUSCENES_ROOT = "/data/nuscenes"
VERSION       = "v1.0-mini"
OUTPUT_DIR    = "/data/nuscenes_masks"   # where generated masks are saved
IMG_HEIGHT    = 320                       # target resolution
IMG_WIDTH     = 640
PATCH_SIZE    = 60.0                      # metres — map query radius around ego
# ─────────────────────────────────────────────────────────────────────────────

# nuScenes ships one map file per geographic location. This maps location
# name → map filename (same for both mini and full trainval).
LOCATION_TO_MAP = {
    "singapore-onenorth"   : "singapore-onenorth",
    "singapore-hollandvillage": "singapore-hollandvillage",
    "singapore-queenstown" : "singapore-queenstown",
    "boston-seaport"       : "boston-seaport",
}


# ── GEOMETRY HELPERS ─────────────────────────────────────────────────────────

def transform_matrix(translation: np.ndarray, rotation: Quaternion,
                     inverse: bool = False) -> np.ndarray:
    """
    Build a 4×4 homogeneous transform from a translation vector and a
    pyquaternion Quaternion.  Set inverse=True to get the reverse transform.
    """
    tm = np.eye(4)
    tm[:3, :3] = rotation.rotation_matrix
    tm[:3,  3] = translation
    if inverse:
        tm = np.linalg.inv(tm)
    return tm


def world_to_pixel(points_world: np.ndarray,
                   ego_pose: dict,
                   cam_calibration: dict,
                   orig_img_hw: tuple) -> np.ndarray:
    """
    Project an array of 3D world points (N×3) into pixel coordinates (N×2).

    Pipeline:
        world → ego frame → camera frame → normalised → pixel

    Args:
        points_world     : (N, 3) float array in world (map) coordinates
        ego_pose         : nuScenes ego_pose record
        cam_calibration  : nuScenes calibrated_sensor record for the camera
        orig_img_hw      : (H, W) of the *original* nuScenes image (900×1600)

    Returns:
        pixels           : (N, 2) int array of (col, row) pixel coords
                           Points behind the camera are given coords (-1, -1).
    """
    N = points_world.shape[0]

    # ── 1. World → ego frame ─────────────────────────────────────────────────
    T_world_to_ego = transform_matrix(
        np.array(ego_pose["translation"]),
        Quaternion(ego_pose["rotation"]),
        inverse=True,
    )
    pts_h = np.hstack([points_world, np.ones((N, 1))])     # (N, 4) homogeneous
    pts_ego = (T_world_to_ego @ pts_h.T).T[:, :3]          # (N, 3)

    # ── 2. Ego frame → camera frame ──────────────────────────────────────────
    T_ego_to_cam = transform_matrix(
        np.array(cam_calibration["translation"]),
        Quaternion(cam_calibration["rotation"]),
        inverse=True,
    )
    pts_ego_h = np.hstack([pts_ego, np.ones((N, 1))])
    pts_cam   = (T_ego_to_cam @ pts_ego_h.T).T[:, :3]      # (N, 3)

    # ── 3. Filter points behind the camera (z ≤ 0) ───────────────────────────
    valid = pts_cam[:, 2] > 0

    # ── 4. Camera frame → pixel coordinates ─────────────────────────────────
    K = np.array(cam_calibration["camera_intrinsic"])       # 3×3
    pts_img = (K @ pts_cam.T).T                             # (N, 3)
    pts_img[:, 0] /= pts_img[:, 2]
    pts_img[:, 1] /= pts_img[:, 2]

    # ── 5. Scale to target resolution ────────────────────────────────────────
    orig_h, orig_w = orig_img_hw
    scale_x = IMG_WIDTH  / orig_w
    scale_y = IMG_HEIGHT / orig_h
    pts_img[:, 0] *= scale_x
    pts_img[:, 1] *= scale_y

    pixels = pts_img[:, :2].astype(np.float32)
    pixels[~valid] = -1    # mark behind-camera points as invalid

    return pixels


# ── MASK GENERATION ─────────────────────────────────────────────────────────

def get_map_for_scene(nusc: NuScenes, scene_token: str,
                      map_cache: dict) -> NuScenesMap:
    """Return (and cache) the NuScenesMap object for a scene's location."""
    scene   = nusc.get("scene", scene_token)
    log     = nusc.get("log", scene["log_token"])
    location = log["location"]
    if location not in map_cache:
        map_cache[location] = NuScenesMap(
            dataroot=NUSCENES_ROOT,
            map_name=LOCATION_TO_MAP[location],
        )
    return map_cache[location]


def generate_mask_for_sample(nusc: NuScenes,
                             nusc_map: NuScenesMap,
                             sample_data_token: str) -> np.ndarray:
    """
    Generate the drivable-area binary mask for one CAM_FRONT sample.

    Returns
    -------
    mask : np.ndarray, shape (IMG_HEIGHT, IMG_WIDTH), dtype uint8
           255 = drivable, 0 = non-drivable
    """
    # ── Load sample_data, ego_pose, calibration ──────────────────────────────
    sd        = nusc.get("sample_data", sample_data_token)
    ego_pose  = nusc.get("ego_pose", sd["ego_pose_token"])
    calibration = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])

    ego_xy = np.array(ego_pose["translation"][:2])   # (x, y) in world frame

    # ── Query drivable_area polygons around the ego position ─────────────────
    patch_box    = (ego_xy[0], ego_xy[1], PATCH_SIZE, PATCH_SIZE)
    patch_angle  = 0.0   # axis-aligned patch is fine

    records = nusc_map.get_records_in_patch(
        patch_box, patch_angle, layer_names=["drivable_area"]
    )

    mask = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)

    if not records["drivable_area"]:
        return mask    # no drivable area in this frame (rare edge case)

    orig_hw = (sd["height"], sd["width"])   # typically (900, 1600)

    for da_token in records["drivable_area"]:
        da_record = nusc_map.get("drivable_area", da_token)

        for poly_token in da_record["polygon_tokens"]:
            polygon = nusc_map.get("polygon", poly_token)

            # Gather the 3D world-frame vertices of this polygon
            nodes = polygon["exterior_node_tokens"]
            pts_world = []
            for node_token in nodes:
                node  = nusc_map.get("node", node_token)
                # Map layer is 2D; set z = 0 (ground plane assumption)
                pts_world.append([node["x"], node["y"], 0.0])

            if len(pts_world) < 3:
                continue

            pts_world = np.array(pts_world, dtype=np.float64)

            # Project world → pixel
            pixels = world_to_pixel(pts_world, ego_pose, calibration, orig_hw)

            # Discard vertices behind the camera
            valid_mask = (pixels[:, 0] >= 0) & (pixels[:, 1] >= 0)
            valid_pixels = pixels[valid_mask]

            if len(valid_pixels) < 3:
                continue

            # Clip to image boundaries
            valid_pixels[:, 0] = np.clip(valid_pixels[:, 0], 0, IMG_WIDTH  - 1)
            valid_pixels[:, 1] = np.clip(valid_pixels[:, 1], 0, IMG_HEIGHT - 1)

            contour = valid_pixels.reshape(-1, 1, 2).astype(np.int32)
            cv2.fillPoly(mask, [contour], color=255)

    return mask


# ── BATCH PROCESSING ─────────────────────────────────────────────────────────

def generate_all_masks(nusc: NuScenes,
                       tokens: list,
                       split: str = "train") -> None:
    """
    Generate and save masks for all tokens in a split.

    Saves each mask as a lossless grayscale PNG:
        <OUTPUT_DIR>/<split>/<sample_data_token>.png
    Also saves a JSON index:
        <OUTPUT_DIR>/<split>/index.json
        → maps token → {"image_path": ..., "mask_path": ...}
    """
    out_dir = Path(OUTPUT_DIR) / split
    out_dir.mkdir(parents=True, exist_ok=True)

    map_cache  = {}
    index      = {}
    skipped    = 0

    for token in tqdm(tokens, desc=f"Generating {split} masks"):
        try:
            sd    = nusc.get("sample_data", token)
            scene_token = nusc.get("sample", sd["sample_token"])["scene_token"]

            nusc_map = get_map_for_scene(nusc, scene_token, map_cache)
            mask     = generate_mask_for_sample(nusc, nusc_map, token)

            mask_path = out_dir / f"{token}.png"
            cv2.imwrite(str(mask_path), mask)

            img_path = os.path.join(nusc.dataroot, sd["filename"])
            index[token] = {
                "image_path": img_path,
                "mask_path" : str(mask_path),
            }

        except Exception as e:
            print(f"\n[WARN] Skipping token {token}: {e}")
            skipped += 1

    # Save index
    index_path = out_dir / "index.json"
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    print(f"\n{split}: generated {len(index)} masks, skipped {skipped}")
    print(f"Index saved → {index_path}")


def visualize_sample(nusc: NuScenes, token: str,
                     mask: np.ndarray,
                     save_path: str = "debug_overlay.jpg") -> None:
    """
    Overlay the generated mask on the camera image for visual sanity-check.
    Green = drivable area.
    """
    sd       = nusc.get("sample_data", token)
    img_path = os.path.join(nusc.dataroot, sd["filename"])
    img      = cv2.imread(img_path)
    img      = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))

    overlay       = img.copy()
    green_channel = np.zeros_like(img)
    green_channel[:, :, 1] = mask    # green where drivable

    overlay = cv2.addWeighted(img, 0.7, green_channel, 0.3, 0)

    # Draw mask boundary for clarity
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 1)

    cv2.imwrite(save_path, overlay)
    print(f"Debug overlay saved → {save_path}")


# ── ENTRY POINT ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from step1_setup import (
        load_nuscenes,
        get_train_val_scenes,
        get_all_cam_front_tokens,
    )

    nusc = load_nuscenes()
    train_scenes, val_scenes = get_train_val_scenes()

    train_tokens = get_all_cam_front_tokens(nusc, train_scenes)
    val_tokens   = get_all_cam_front_tokens(nusc, val_scenes)

    # Generate masks for both splits
    generate_all_masks(nusc, train_tokens, split="train")
    generate_all_masks(nusc, val_tokens,   split="val")

    # Quick visual sanity check on the first training sample
    if train_tokens:
        sd   = nusc.get("sample_data", train_tokens[0])
        scene_token = nusc.get("sample", sd["sample_token"])["scene_token"]
        map_cache   = {}
        nusc_map    = get_map_for_scene(nusc, scene_token, map_cache)
        mask        = generate_mask_for_sample(nusc, nusc_map, train_tokens[0])
        visualize_sample(nusc, train_tokens[0], mask, save_path="debug_overlay.jpg")

        drivable_pct = (mask > 0).mean() * 100
        print(f"\nSanity check: drivable pixels = {drivable_pct:.1f}%  (typical: 10–35%)")
