"""Track bees and wasps across top-down hive-entrance videos with ByteTrack.

Loads a bee/wasp `.pt` model once per batch (plus an optional `--pv-model` for
Stage-2 pollen/varroa crop inspection), processes each video from `--source`
with bounded motion trails, entrance-line IN/OUT counting, and wasp streak
alerts, and writes annotated MP4s and `tracking_summary.json` to `--output`.
"""

import argparse
from collections import deque
import glob
import json
import os
import sys
import time
import cv2
import torch
from ultralytics import YOLO

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "03_model_training", "runs", "detect"))
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.webm'}

DEFAULT_MODEL_CANDIDATES = [
    "bee_wasp_model_75_640",
    "bee_wasp_model_50_512",
    "bee_wasp_model_50_448",
    "bee_wasp_model_150_384",
]


def resolve_default_model():
    for name in DEFAULT_MODEL_CANDIDATES:
        pt = os.path.join(RUNS_DIR, name, "weights", "best.pt")
        if os.path.isfile(pt):
            return pt
    raise FileNotFoundError(f"No trained bee/wasp model found under {RUNS_DIR}")


def draw_tag(img, x1, y1, text, color):
    tw, th = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    ty = max(th + 6, y1)
    cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 4, ty), color, -1)
    cv2.putText(img, text, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def process_video(model, pv_model, video_path, output_dir, args):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    stem = os.path.splitext(os.path.basename(video_path))[0]
    out_video_path = os.path.join(output_dir, f"tracked_{stem}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video writer: {out_video_path}")

    bee_id = next((idx for idx, name in model.names.items() if name.lower() == "bee"), None)
    wasp_id = next((idx for idx, name in model.names.items() if name.lower() == "wasp"), None)

    line_y = int(height * args.line_pos)
    trails = {}
    last_side = {}
    last_seen = {}
    seen_bees = set()
    seen_wasps = set()
    wasp_streak = 0
    wasp_alerts = 0
    in_count = 0
    out_count = 0
    pollen_hits = 0
    varroa_hits = 0
    frame_idx = 0
    t0 = time.perf_counter()

    # Reset Ultralytics predictor state between videos in a batch
    if hasattr(model, "predictor") and model.predictor is not None:
        model.predictor = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.max_frames and frame_idx >= args.max_frames:
                break
            frame_idx += 1

            results = model.track(
                frame,
                persist=True,
                tracker=args.tracker,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                verbose=False,
            )[0]

            annotated = frame.copy()
            cv2.line(annotated, (0, line_y), (width, line_y), (255, 220, 0), 2)

            frame_bees = 0
            frame_wasps = 0

            if results.boxes is not None and len(results.boxes) > 0:
                boxes_xyxy = results.boxes.xyxy.cpu().numpy()
                classes = results.boxes.cls.cpu().numpy().astype(int)
                confs = results.boxes.conf.cpu().numpy()
                ids = (
                    results.boxes.id.cpu().numpy().astype(int)
                    if results.boxes.id is not None
                    else [-1] * len(boxes_xyxy)
                )

                for box, cls, conf, tid in zip(boxes_xyxy, classes, confs, ids):
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, min(width, x1)), max(0, min(height, y1))
                    x2, y2 = max(0, min(width, x2)), max(0, min(height, y2))
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    if tid >= 0:
                        if tid not in trails:
                            trails[tid] = deque(maxlen=args.trail_len)
                        trails[tid].append((cx, cy))
                        last_seen[tid] = frame_idx

                    if cls == bee_id:
                        frame_bees += 1
                        if tid >= 0:
                            seen_bees.add(tid)
                            side = -1 if cy < line_y - 6 else (1 if cy > line_y + 6 else 0)
                            if side != 0:
                                prev = last_side.get(tid, 0)
                                if prev == -1 and side == 1:
                                    in_count += 1
                                elif prev == 1 and side == -1:
                                    out_count += 1
                                last_side[tid] = side

                        col = (0, 210, 0)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
                        draw_tag(annotated, x1, y1, f"bee #{tid} {conf:.2f}" if tid >= 0 else f"bee {conf:.2f}", col)

                        if pv_model is not None and x2 > x1 and y2 > y1:
                            crop = frame[y1:y2, x1:x2]
                            pv_res = pv_model(crop, conf=args.pv_conf, verbose=False)[0]
                            if pv_res.boxes is not None and len(pv_res.boxes) > 0:
                                for *pbox, pconf, pcls in pv_res.boxes.data.cpu().numpy():
                                    px1, py1, px2, py2 = map(int, pbox)
                                    cname = pv_model.names.get(int(pcls), str(int(pcls))).lower()
                                    if cname == "varroa":
                                        varroa_hits += 1
                                        pcol = (0, 0, 255)
                                    elif cname == "pollen":
                                        pollen_hits += 1
                                        pcol = (255, 140, 0)
                                    else:
                                        pcol = (200, 200, 0)
                                    cv2.rectangle(annotated, (x1 + px1, y1 + py1), (x1 + px2, y1 + py2), pcol, 2)
                                    draw_tag(annotated, x1 + px1, y1 + py1, f"{cname} {pconf:.2f}", pcol)

                    elif cls == wasp_id:
                        frame_wasps += 1
                        if tid >= 0:
                            seen_wasps.add(tid)
                        col = (0, 0, 235)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
                        draw_tag(annotated, x1, y1, f"WASP #{tid} {conf:.2f}" if tid >= 0 else f"WASP {conf:.2f}", col)

                    if tid >= 0 and len(trails[tid]) > 1:
                        pts = list(trails[tid])
                        tcol = (0, 0, 235) if cls == wasp_id else (0, 230, 120)
                        for k in range(1, len(pts)):
                            cv2.line(annotated, pts[k - 1], pts[k], tcol, 2)

            if frame_idx % 60 == 0:
                stale = [tid for tid, f in last_seen.items() if frame_idx - f > 120]
                for tid in stale:
                    trails.pop(tid, None)
                    last_side.pop(tid, None)
                    last_seen.pop(tid, None)

            if frame_wasps > 0:
                wasp_streak += 1
                if wasp_streak == args.wasp_alert_frames:
                    wasp_alerts += 1
            else:
                wasp_streak = 0

            elapsed = max(1e-6, time.perf_counter() - t0)
            proc_fps = frame_idx / elapsed
            cv2.rectangle(annotated, (8, 8), (370, 96), (20, 20, 20), -1)
            cv2.putText(annotated, f"HiveWatch | FPS: {proc_fps:.1f} | Frame: {frame_idx}/{total_frames}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(annotated, f"Bees: {frame_bees} (unique {len(seen_bees)}) | IN: {in_count} OUT: {out_count}", (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 240, 100), 1, cv2.LINE_AA)
            wasp_color = (0, 60, 255) if wasp_streak >= args.wasp_alert_frames else (200, 200, 200)
            wasp_txt = f"WASP ALERT! active={frame_wasps} alerts={wasp_alerts}" if wasp_streak >= args.wasp_alert_frames else f"Wasps: {frame_wasps} (unique {len(seen_wasps)})"
            cv2.putText(annotated, wasp_txt, (16, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, wasp_color, 1, cv2.LINE_AA)

            writer.write(annotated)
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - t0
    return {
        "video": os.path.basename(video_path),
        "output": os.path.basename(out_video_path),
        "frames_processed": frame_idx,
        "elapsed_sec": round(elapsed, 2),
        "avg_fps": round(frame_idx / max(1e-6, elapsed), 2),
        "unique_bees": len(seen_bees),
        "unique_wasps": len(seen_wasps),
        "bees_in": in_count,
        "bees_out": out_count,
        "wasp_alerts": wasp_alerts,
        "pollen_hits": pollen_hits,
        "varroa_hits": varroa_hits,
    }


def main():
    parser = argparse.ArgumentParser(description="HiveWatch ByteTrack video tracker")
    parser.add_argument("--source", default=os.path.join(CURRENT_DIR, "source_videos"), help="Video file or directory")
    parser.add_argument("--output", default=os.path.join(CURRENT_DIR, "results"), help="Output directory")
    parser.add_argument("--model", default=None, help="Path to bee/wasp .pt model")
    parser.add_argument("--pv-model", default=None, help="Optional Stage-2 pollen/varroa .pt model")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config")
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--pv-conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--line-pos", type=float, default=0.5, help="Normalized Y position of hive entrance line")
    parser.add_argument("--trail-len", type=int, default=25)
    parser.add_argument("--wasp-alert-frames", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames per video (0 = full video)")
    args = parser.parse_args()

    model_path = args.model or resolve_default_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading model: {model_path} (device={device})")
    model = YOLO(model_path)

    pv_model = None
    if args.pv_model:
        if not os.path.isfile(args.pv_model):
            raise FileNotFoundError(f"Stage-2 pollen/varroa model not found: {args.pv_model}")
        pv_model = YOLO(args.pv_model)
        print(f"[INFO] Loaded Stage-2 PV model: {args.pv_model}")

    if os.path.isfile(args.source):
        videos = [args.source]
    elif os.path.isdir(args.source):
        videos = sorted(
            {
                p
                for ext in VIDEO_EXTENSIONS
                for p in (
                    glob.glob(os.path.join(args.source, f"*{ext}"))
                    + glob.glob(os.path.join(args.source, f"*{ext.upper()}"))
                )
            }
        )
    else:
        raise FileNotFoundError(f"Source not found: {args.source}")

    if not videos:
        raise RuntimeError(f"No videos found in {args.source}")

    os.makedirs(args.output, exist_ok=True)
    reports = []
    for idx, vpath in enumerate(videos, 1):
        print(f"[{idx}/{len(videos)}] Tracking {os.path.basename(vpath)}...")
        rep = process_video(model, pv_model, vpath, args.output, args)
        reports.append(rep)
        print(
            f"   -> frames={rep['frames_processed']} | fps={rep['avg_fps']} | "
            f"bees={rep['unique_bees']} (IN:{rep['bees_in']} OUT:{rep['bees_out']}) | "
            f"wasps={rep['unique_wasps']} (alerts:{rep['wasp_alerts']})"
        )

    summary_path = os.path.join(args.output, "tracking_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"model": os.path.relpath(model_path, CURRENT_DIR), "videos": reports}, f, indent=2)
    print(f"[INFO] Completed {len(reports)} video(s). Summary: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)
