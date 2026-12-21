"""Detect bees and wasps in images using a single model or weighted ensemble.

Reads images from `--input` using one or more trained bee/wasp `.pt` models
and an optional Stage-2 pollen/varroa crop model (`--pv-model`). Writes
annotated images and `detection_summary.json` to `--output`.
"""

import argparse
import glob
import json
import os
import sys
import time
import traceback
import cv2
import numpy as np
from ultralytics import YOLO

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "03_model_training", "runs", "detect"))
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

DEFAULT_BEE_MODELS = [
    ("bee_wasp_model_75_640", 0.65),
    ("bee_wasp_model_50_512", 0.61),
    ("bee_wasp_model_50_448", 0.58),
]


def discover_existing_models(candidates):
    found_paths = []
    perf_map = {}
    for name, score in candidates:
        pt = os.path.join(RUNS_DIR, name, "weights", "best.pt")
        if os.path.isfile(pt):
            found_paths.append(pt)
            perf_map[name] = score
    return found_paths, perf_map


class EnsembleDetector:
    def __init__(
        self,
        model_paths,
        conf_threshold=0.45,
        iou_threshold=0.25,
        ensemble_method="weighted_avg",
        auto_weights=True,
        model_performances=None,
        min_vote=0.5,
        cross_class_iou=0.45,
    ):
        self.min_vote = min_vote
        self.cross_class_iou = cross_class_iou
        self.models = []
        self.model_paths = []
        self.conf_thresh = conf_threshold
        self.iou_thresh = iou_threshold
        self.ensemble_method = ensemble_method
        self.model_performances = model_performances or {}
        self.weights = []

        for path in model_paths:
            if not path.lower().endswith(".pt"):
                raise ValueError(f"Expected a .pt model file, got: {path}")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Model file not found: {path}")
            self.models.append(YOLO(path))
            self.model_paths.append(path)
        if not self.models:
            raise ValueError(f"No valid .pt model files found in: {model_paths}")

        n = len(self.models)
        if auto_weights and ensemble_method == "weighted_avg" and self.model_performances:
            avg = sum(self.model_performances.values()) / len(self.model_performances)
            raw = []
            for m, m_path in zip(self.models, self.model_paths):
                resolved_path = getattr(m, "ckpt_path", None) or m_path
                name = os.path.basename(os.path.dirname(os.path.dirname(resolved_path)))
                raw.append(self.model_performances.get(name, avg))
            s = sum(raw) or 1.0
            self.weights = [r / s for r in raw]
        else:
            self.weights = [1.0 / n] * n

        self.class_names = self.models[0].names

    @staticmethod
    def _iou(b1, b2):
        x11, y11, x12, y12 = b1
        x21, y21, x22, y22 = b2
        xi1, yi1 = max(x11, x21), max(y11, y21)
        xi2, yi2 = min(x12, x22), min(y12, y22)
        inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
        a1 = max(0.0, x12 - x11) * max(0.0, y12 - y11)
        a2 = max(0.0, x22 - x21) * max(0.0, y22 - y21)
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0

    def detect(self, img):
        if len(self.models) == 1:
            res = self.models[0](img, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)[0]
            out = []
            if res.boxes is not None and len(res.boxes) > 0:
                for *box, conf, cls in res.boxes.data.cpu().numpy():
                    out.append({
                        "bbox": [float(b) for b in box],
                        "confidence": float(conf),
                        "class": int(cls),
                        "score": float(conf),
                    })
            return self._suppress_cross_class(out)

        preds = []
        for m_idx, (model, w) in enumerate(zip(self.models, self.weights)):
            res = model(img, conf=self.conf_thresh, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                for *box, conf, cls in res.boxes.data.cpu().numpy():
                    preds.append({
                        "bbox": [float(b) for b in box],
                        "confidence": float(conf),
                        "class": int(cls),
                        "weight": w,
                        "model_idx": m_idx,
                    })
        return self._merge(preds)

    def _merge(self, preds):
        if not preds:
            return []
        preds.sort(key=lambda x: x["confidence"], reverse=True)
        merged = []
        used = [False] * len(preds)
        ensemble_w = sum(self.weights) or 1.0

        for i, p in enumerate(preds):
            if used[i]:
                continue
            group = [p]
            seen_models = {p["model_idx"]} if "model_idx" in p else set()
            used[i] = True
            for j in range(i + 1, len(preds)):
                if (
                    not used[j]
                    and preds[j]["class"] == p["class"]
                    and self._iou(p["bbox"], preds[j]["bbox"]) > self.iou_thresh
                ):
                    used[j] = True
                    m_idx = preds[j].get("model_idx")
                    if m_idx is None or m_idx not in seen_models:
                        group.append(preds[j])
                        if m_idx is not None:
                            seen_models.add(m_idx)
            # Keep a box only when models holding at least `min_vote` of the
            # ensemble weight agree on it; one-model outliers are dropped.
            total_w = sum(d["weight"] for d in group)
            vote = total_w / ensemble_w
            if vote < self.min_vote:
                continue
            if self.ensemble_method == "weighted_avg":
                bbox = sum(np.array(d["bbox"]) * d["weight"] for d in group) / total_w
                conf = sum(d["confidence"] * d["weight"] for d in group) / total_w
                merged.append({"bbox": bbox.tolist(), "confidence": float(conf), "class": p["class"], "score": float(conf * vote)})
            else:
                best = max(group, key=lambda x: x["confidence"])
                merged.append({"bbox": best["bbox"], "confidence": best["confidence"], "class": best["class"], "score": float(best["confidence"] * vote)})
        return self._suppress_cross_class(merged)

    def _suppress_cross_class(self, boxes):
        """Drop a box when a stronger box of another class covers the same object."""
        boxes.sort(key=lambda b: b["score"], reverse=True)
        kept = []
        for b in boxes:
            if all(
                k["class"] == b["class"] or self._iou(k["bbox"], b["bbox"]) <= self.cross_class_iou
                for k in kept
            ):
                kept.append(b)
        for b in kept:
            b.pop("score", None)
        return kept


def draw_label(img, x1, y1, text, color):
    tw, th = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
    ty = max(th + 6, y1)
    cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 4, ty), color, -1)
    cv2.putText(img, text, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def process_images(args):
    if args.models:
        bee_paths = args.models
        perf_map = {}
    else:
        found, perf_map = discover_existing_models(DEFAULT_BEE_MODELS)
        if not found:
            raise FileNotFoundError(f"No trained bee/wasp models found under {RUNS_DIR}")
        bee_paths = found[:1] if args.mode == "single" else found

    bee_det = EnsembleDetector(
        model_paths=bee_paths,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        ensemble_method="weighted_avg",
        auto_weights=True,
        model_performances=perf_map,
    )

    pv_det = None
    if args.pv_model:
        if not os.path.isfile(args.pv_model):
            raise FileNotFoundError(f"Stage-2 pollen/varroa model not found: {args.pv_model}")
        pv_det = EnsembleDetector(model_paths=[args.pv_model], conf_threshold=args.pv_conf, iou_threshold=0.25)
        print(f"[INFO] Stage-2 Pollen/Varroa crop model loaded: {args.pv_model}")

    os.makedirs(args.output, exist_ok=True)
    imgs = sorted(
        {
            p
            for ext in IMAGE_EXTENSIONS
            for p in (
                glob.glob(os.path.join(args.input, f"*{ext}"))
                + glob.glob(os.path.join(args.input, f"*{ext.upper()}"))
            )
        }
    )
    print(f"[INFO] Mode={args.mode} | Models={[os.path.basename(os.path.dirname(os.path.dirname(p))) for p in bee_paths]} | Images={len(imgs)}")

    bee_id = next((idx for idx, name in bee_det.class_names.items() if name.lower() == "bee"), None)
    wasp_id = next((idx for idx, name in bee_det.class_names.items() if name.lower() == "wasp"), None)
    if bee_id is None or wasp_id is None:
        print(f"[WARNING] Unexpected class map: {bee_det.class_names}")

    summary = {"mode": args.mode, "conf": args.conf, "models": [os.path.relpath(p, CURRENT_DIR) for p in bee_paths], "images": []}

    for idx, path in enumerate(imgs, 1):
        fname = os.path.basename(path)
        t0 = time.perf_counter()
        try:
            img = cv2.imread(path)
            if img is None:
                print(f"[ERROR] Cannot read {fname}")
                continue
            img_h, img_w = img.shape[:2]
            out = img.copy()
            preds = bee_det.detect(img)
            counts = {"bee": 0, "wasp": 0, "pollen": 0, "varroa": 0}

            for p in preds:
                x1, y1, x2, y2 = map(int, p["bbox"])
                x1, y1 = max(0, min(img_w, x1)), max(0, min(img_h, y1))
                x2, y2 = max(0, min(img_w, x2)), max(0, min(img_h, y2))
                cls, conf = p["class"], p["confidence"]

                if cls == bee_id:
                    counts["bee"] += 1
                    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
                    draw_label(out, x1, y1, f"bee {conf:.2f}", (0, 200, 0))
                    if pv_det is not None and x2 > x1 and y2 > y1:
                        crop = img[y1:y2, x1:x2]
                        for pp in pv_det.detect(crop):
                            px1, py1, px2, py2 = map(int, pp["bbox"])
                            gx1, gy1, gx2, gy2 = x1 + px1, y1 + py1, x1 + px2, y1 + py2
                            cname = pv_det.class_names.get(pp["class"], str(pp["class"])).lower()
                            if cname in counts:
                                counts[cname] += 1
                            col = (0, 0, 255) if cname == "varroa" else (255, 140, 0)
                            cv2.rectangle(out, (gx1, gy1), (gx2, gy2), col, 2)
                            draw_label(out, gx1, gy1, f"{cname} {pp['confidence']:.2f}", col)
                elif cls == wasp_id:
                    counts["wasp"] += 1
                    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 230), 2)
                    draw_label(out, x1, y1, f"wasp {conf:.2f}", (0, 0, 230))

            cv2.imwrite(os.path.join(args.output, fname), out)
            ms = (time.perf_counter() - t0) * 1000.0
            summary["images"].append({"file": fname, "counts": counts, "ms": round(ms, 1)})
            print(f"[{idx}/{len(imgs)}] {fname}: bee={counts['bee']} wasp={counts['wasp']} ({ms:.0f} ms)")
        except Exception as exc:
            print(f"[ERROR] {fname}: {exc}")
            traceback.print_exc()

    with open(os.path.join(args.output, "detection_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Saved {len(summary['images'])} images + detection_summary.json to {args.output}")


def main():
    parser = argparse.ArgumentParser(description="HiveWatch image detector")
    parser.add_argument("--mode", choices=["single", "ensemble"], default="single")
    parser.add_argument("--models", nargs="*", default=None, help="Explicit .pt weight path(s)")
    parser.add_argument("--pv-model", default=None, help="Optional Stage-2 pollen/varroa .pt path")
    parser.add_argument("--input", default=os.path.join(CURRENT_DIR, "source_images"))
    parser.add_argument("--output", default=os.path.join(CURRENT_DIR, "results"))
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--pv-conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.25)
    args = parser.parse_args()
    process_images(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)
