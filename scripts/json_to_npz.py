"""Convert Motion-X++ JSON clips to GMR-compatible NPZ with Coordinate Transform.

Reads JSON, transforms from Camera Space (Y-down) to World Space (Z-up),
aligns the starting position, and saves to GMR's expected format.
"""

import argparse
import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as sRot

def convert_to_gmr_npz(json_path: Path, npz_path: Path) -> None:
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    annotations = data.get("annotations", [])
    T = len(annotations)
    if T == 0:
        raise ValueError("No annotations found in JSON.")

    root_orient = np.zeros((T, 3), dtype=np.float32)
    pose_body = np.zeros((T, 63), dtype=np.float32)
    trans = np.zeros((T, 3), dtype=np.float32)

    # Pad Betas from 10 to 16
    raw_betas = annotations[0]["smplx_params"]["betas"]
    betas = np.zeros(16, dtype=np.float32)
    num_b = min(len(raw_betas), 16)
    betas[:num_b] = raw_betas[:num_b]

    # --- THE FIX: Coordinate Transform (Camera -> World) ---
    # Rotate -90 degrees around X to make Z point UP instead of forward
    coord_transform = sRot.from_euler('x', -90, degrees=True)

    for i, ann in enumerate(annotations):
        sp = ann["smplx_params"]
        
        # 1. Transform Translation
        raw_trans = np.array(sp["trans"])
        trans[i] = coord_transform.apply(raw_trans)
        
        # 2. Transform Root Orientation
        r_old = sRot.from_rotvec(sp["root_orient"])
        r_new = coord_transform * r_old
        root_orient[i] = r_new.as_rotvec()
        
        # Body pose is local (relative to parent), so it doesn't need global rotation
        pose_body[i] = sp["pose_body"]

    # --- THE FIX: Ground Alignment ---
    # Center the robot at X=0, Y=0, and set pelvis height to ~0.95m 
    # so it starts on the floor instead of underground or in the sky.
    start_offset = trans[0].copy()
    start_offset[2] -= 0.95 
    trans = trans - start_offset

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        root_orient=root_orient,
        pose_body=pose_body,
        trans=trans,
        betas=betas,
        gender=np.array("neutral"),
        mocap_frame_rate=np.array(30)
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)

    if in_path.is_file():
        convert_to_gmr_npz(in_path, out_path)
        return

    json_files = sorted(in_path.rglob("*.json"))
    for jf in json_files:
        npz_file = (out_path / jf.relative_to(in_path)).with_suffix(".npz")
        convert_to_gmr_npz(jf, npz_file)
        print(f"Converted {jf.name}")

if __name__ == "__main__":
    main()