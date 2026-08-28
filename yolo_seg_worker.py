#!/usr/bin/env python3
"""Persistent YOLO-seg inference worker (lab-equipment segmentation).

Runs inside the `lingbot-depth` conda env -- same reason as refine_worker.py:
the ZED SDK's env (pyzed) can't hold a torch stack, so anything torch-based
runs here as a subprocess and talks to view_streams.py over stdin/stdout, one
JSON request per line in, one JSON response per line out. Keeping the process
alive means the model load happens once, not on every toggle/frame.

Model: an Ultralytics YOLO SegmentationModel (best.pt) with 19 lab-equipment
classes (beaker, pipette, pipette tip, pcr tube, ...). Trained at 2048px, but
inference imgsz is a per-request speed/quality dial (default 1280).

Request:  {"req_id": int, "in": "<path to .npz with 'rgb' (H,W,3) uint8 RGB>",
           "weights": "<path to best.pt>",  (only read on the first request)
           "imgsz": int (default 1280), "conf": float (default 0.25)}
Response: {"req_id": int, "status": "ok",
           "dets": [{"cls": int, "name": str, "conf": float,
                     "box": [x1,y1,x2,y2],           # full-res pixel coords
                     "poly": [[x,y], ...]}],          # full-res contour, may be []
           "names": {id: name}}                       # sent on every response
       or {"req_id": int, "status": "error", "error": "..."}

Detections are returned in the input frame's native pixel coordinates; the
viewer scales them to whatever tile size it's drawing. Polygons are strided to
at most MAX_POLY_PTS points to keep the stdout payload small.
"""
import sys
import json
import time
import numpy as np

MAX_POLY_PTS = 160  # cap contour points per detection so the JSON line stays small


def stride_poly(xy):
    """xy: (N,2) float array -> list of [int,int], at most MAX_POLY_PTS points."""
    n = len(xy)
    if n == 0:
        return []
    if n > MAX_POLY_PTS:
        idx = np.linspace(0, n - 1, MAX_POLY_PTS).astype(int)
        xy = xy[idx]
    return [[int(round(x)), int(round(y))] for x, y in xy]


def main():
    from ultralytics import YOLO
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    model = None  # lazily loaded from the first request's "weights" path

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
            if model is None:
                t0 = time.time()
                model = YOLO(req["weights"])
                # warm up so the first real frame isn't slow
                model.predict(np.zeros((640, 640, 3), dtype=np.uint8),
                              imgsz=req.get("imgsz", 1280), device=device, verbose=False)
                print(f"[yolo] loaded {req['weights']} on {device} "
                      f"in {time.time() - t0:.2f}s", file=sys.stderr, flush=True)

            data = np.load(req["in"])
            rgb = data["rgb"]  # (H, W, 3) uint8, RGB order

            res = model.predict(rgb, imgsz=req.get("imgsz", 1280),
                                conf=req.get("conf", 0.25), device=device, verbose=False)[0]

            names = {int(k): v for k, v in res.names.items()}
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                polys = res.masks.xy if res.masks is not None else [np.empty((0, 2))] * len(boxes)
                for box, c, cf, poly in zip(boxes, clss, confs, polys):
                    dets.append({
                        "cls": int(c),
                        "name": names.get(int(c), str(int(c))),
                        "conf": float(cf),
                        "box": [int(round(v)) for v in box.tolist()],
                        "poly": stride_poly(np.asarray(poly)),
                    })
            print(json.dumps({"req_id": req_id, "status": "ok",
                              "dets": dets, "names": names}), flush=True)
        except Exception as e:
            print(json.dumps({"req_id": req_id, "status": "error", "error": str(e)}), flush=True)


if __name__ == "__main__":
    main()
