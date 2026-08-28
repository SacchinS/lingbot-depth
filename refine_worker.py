#!/usr/bin/env python3
"""Persistent LingBot-Depth refine worker.

Runs inside the `lingbot-depth` conda env (kept separate from the ZED SDK's
env, since pyzed and LingBot-Depth's torch/xformers stack can't coexist in
one env -- see README notes in view_streams.py). view_streams.py launches
this once as a subprocess and talks to it over stdin/stdout: one JSON
request per line in, one JSON response per line out. Keeping the process
alive across requests means the ~26s model load only happens once, not on
every refine.

Request:  {"req_id": int, "in": "<path to .npz with rgb/depth/intrinsics>", "out": "<path to write result .npz>",
           "resolution_level": int (0-9, default 9), "need_points": bool (default true)}
Response: {"req_id": int, "status": "ok"} or {"req_id": int, "status": "error", "error": "..."}

resolution_level controls how many tokens the ViT-L encoder works over (independent
of the input image's actual resolution -- the model always bilinearly upsamples back
to the input size), so it's a pure speed/quality dial: benchmarked against both the
bundled example and live ZED footage, resolution_level=3 runs ~1.9x faster than the
default (9) with no visible quality difference. need_points=False skips computing and
serializing the (H,W,3) refined point cloud, which is ~3x the size of the depth map
alone -- worth skipping whenever the caller only needs the depth-mode visualization.
"""
import sys
import json
import time
import numpy as np
import torch
from mdm.model.v2 import MDMModel

MODEL_ID = "robbyant/lingbot-depth-pretrain-vitl-14-v0.5"


def normalize_intrinsics(intrinsics, width, height):
    intrinsics = intrinsics.copy()
    intrinsics[0, 0] /= width   # fx
    intrinsics[0, 2] /= width   # cx
    intrinsics[1, 1] /= height  # fy
    intrinsics[1, 2] /= height  # cy
    return intrinsics


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[worker] loading {MODEL_ID} on {device} ...", file=sys.stderr, flush=True)
    t0 = time.time()
    model = MDMModel.from_pretrained(MODEL_ID).to(device)
    print(f"[worker] model loaded in {time.time() - t0:.2f}s, ready", file=sys.stderr, flush=True)
    print("READY", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "exit":
            break

        req_id = req["req_id"]
        try:
            resolution_level = req.get("resolution_level", 9)
            need_points = req.get("need_points", True)

            data = np.load(req["in"])
            rgb = data["rgb"]                # (H, W, 3) uint8, RGB order
            depth = data["depth"]            # (H, W) float32, meters, 0 = invalid
            intrinsics = data["intrinsics"]  # (3, 3) float32, raw pixel units

            h, w = rgb.shape[:2]
            image_tensor = torch.tensor(
                rgb / 255.0, dtype=torch.float32, device=device
            ).permute(2, 0, 1).unsqueeze(0)
            depth_tensor = torch.tensor(depth, dtype=torch.float32, device=device)
            intr_tensor = None
            if need_points:
                intr_norm = normalize_intrinsics(intrinsics, w, h)
                intr_tensor = torch.tensor(intr_norm, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                output = model.infer(
                    image_tensor, depth_in=depth_tensor, apply_mask=True,
                    intrinsics=intr_tensor, resolution_level=resolution_level,
                )

            depth_pred = output["depth"].squeeze().cpu().numpy()
            if need_points:
                points_pred = output["points"].squeeze().cpu().numpy()
                np.savez(req["out"], depth_refined=depth_pred, points_refined=points_pred)
            else:
                np.savez(req["out"], depth_refined=depth_pred)
            print(json.dumps({"req_id": req_id, "status": "ok"}), flush=True)
        except Exception as e:
            print(json.dumps({"req_id": req_id, "status": "error", "error": str(e)}), flush=True)


if __name__ == "__main__":
    main()
