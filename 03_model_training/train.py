"""Unified full-resolution YOLO training entrypoint for HiveWatch.

Prepares a deterministic 70/20/10 split under the selected dataset's
`yolo_dataset/` folder, trains on native-resolution images with top-down
rotation and flip augmentation, and writes weights to
`03_model_training/runs/detect/<name>/weights/`.
"""

import argparse
import os
import random
import shutil
import sys
import torch
import yaml
from tqdm import tqdm
from ultralytics import YOLO

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}

DATASET_PRESETS = {
    "bee_vs_wasp": {
        "folder": "bee_vs_wasp_yolo",
        "default_name": "bee_wasp_yolo11s_640",
        "default_imgsz": 640,
        "default_epochs": 75,
    },
    "pollen_vs_varroa": {
        "folder": "pollen_vs_varroa_yolo",
        "default_name": "pollen_varroa_yolo11s_640",
        "default_imgsz": 640,
        "default_epochs": 75,
    },
}


def prepare_yolo_split(data_dir: str, seed: int = 42, force_resplit: bool = False):
    img_dir = os.path.join(data_dir, "images")
    label_dir = os.path.join(data_dir, "labels")
    output_dir = os.path.join(data_dir, "yolo_dataset")

    if not os.path.isdir(img_dir) or not os.path.isdir(label_dir):
        raise FileNotFoundError(f"Expected images/ and labels/ under {data_dir}")

    classes_file = os.path.join(label_dir, "classes.txt")
    if not os.path.isfile(classes_file):
        raise FileNotFoundError(f"Missing classes.txt at {classes_file}")
    with open(classes_file, "r", encoding="utf-8") as f:
        classes = [ln.strip() for ln in f if ln.strip()]

    if force_resplit and os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    splits = ("train", "val", "test")
    for split in splits:
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "labels"), exist_ok=True)

    all_images = sorted(
        f for f in os.listdir(img_dir)
        if os.path.isfile(os.path.join(img_dir, f))
        and os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    )
    if not all_images:
        raise RuntimeError(f"No images found in {img_dir}")

    rng = random.Random(seed)
    rng.shuffle(all_images)

    n = len(all_images)
    n_train = int(0.7 * n)
    n_val = int(0.2 * n)
    split_map = {
        "train": all_images[:n_train],
        "val": all_images[n_train:n_train + n_val],
        "test": all_images[n_train + n_val:],
    }

    existing_counts = {s: len(os.listdir(os.path.join(output_dir, s, "images"))) for s in splits}
    existing_total = sum(existing_counts.values())
    if existing_total == 0:
        for split, files in split_map.items():
            for img_name in tqdm(files, desc=f"[SPLIT] {split}"):
                shutil.copy2(
                    os.path.join(img_dir, img_name),
                    os.path.join(output_dir, split, "images", img_name),
                )
                lbl_name = os.path.splitext(img_name)[0] + ".txt"
                src_lbl = os.path.join(label_dir, lbl_name)
                if os.path.isfile(src_lbl):
                    shutil.copy2(src_lbl, os.path.join(output_dir, split, "labels", lbl_name))
    else:
        empty_expected = [s for s in splits if len(split_map[s]) > 0 and existing_counts[s] == 0]
        if empty_expected:
            raise RuntimeError(
                f"Incomplete split detected in {output_dir} (empty splits: {empty_expected}). "
                "Re-run with --resplit to rebuild cleanly."
            )
        print(f"[INFO] Reusing existing split in {output_dir} ({existing_total} images). Pass --resplit to rebuild.")

    dataset_yaml = {
        "path": output_dir,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(classes)},
        "nc": len(classes),
    }
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml, f, sort_keys=False)

    return yaml_path, classes


def main():
    parser = argparse.ArgumentParser(description="HiveWatch unified full-resolution YOLO trainer")
    parser.add_argument("--dataset", choices=list(DATASET_PRESETS.keys()), default="bee_vs_wasp")
    parser.add_argument("--model", default="yolo11s.pt", help="Base weights (e.g. yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11x.pt)")
    parser.add_argument("--name", default=None, help="Run name under 03_model_training/runs/detect/")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resplit", action="store_true", help="Rebuild 70/20/10 split cleanly")
    args = parser.parse_args()

    preset = DATASET_PRESETS[args.dataset]
    data_dir = os.path.abspath(os.path.join(CURRENT_DIR, "..", "02_custom_dataset", preset["folder"]))
    run_name = args.name or preset["default_name"]
    epochs = args.epochs or preset["default_epochs"]
    imgsz = args.imgsz or preset["default_imgsz"]

    yaml_path, classes = prepare_yolo_split(data_dir, seed=args.seed, force_resplit=args.resplit)
    runs_dir = os.path.join(CURRENT_DIR, "runs", "detect")
    last_pt = os.path.join(runs_dir, run_name, "weights", "last.pt")
    resume = os.path.isfile(last_pt)

    model = YOLO(last_pt if resume else args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Training {run_name} | dataset={args.dataset} | classes={classes} | imgsz={imgsz} | device={device}")

    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=runs_dir,
        name=run_name,
        exist_ok=True,
        resume=resume,
        seed=args.seed,
        degrees=180.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        scale=0.5,
        translate=0.15,
        cos_lr=True,
        patience=15,
    )
    print(f"[INFO] Done. Weights: {os.path.join(runs_dir, run_name, 'weights')}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)
