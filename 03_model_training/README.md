# Model Training

This directory contains the unified YOLO training script (`train.py`), base pretrained weights (`yolo11n.pt`, `yolo11x.pt`), and training outputs under `runs/`.

## Unified Training (`train.py`)

`train.py` trains directly on native-resolution images from `02_custom_dataset/` without offline blurring or downscaling. It creates a deterministic 70/20/10 train/val/test split on first run and reuses it on later runs unless `--resplit` is passed. If `weights/last.pt` exists for the chosen run name, training resumes from that checkpoint automatically.

### Top-Down Augmentation

Because bees enter and exit from any direction under an overhead hive-entrance camera, `train.py` enables:

- `degrees=180.0`, `flipud=0.5`, `fliplr=0.5`
- `mosaic=1.0`, `mixup=0.15`
- `hsv_h=0.015`, `hsv_s=0.6`, `hsv_v=0.4`
- `scale=0.5`, `translate=0.15`
- `cos_lr=True` and early stopping with `patience=15`

### Usage

```bash
# Train the bee/wasp detector (default: yolo11s.pt, 640px, 75 epochs)
python 03_model_training/train.py --dataset bee_vs_wasp --model yolo11s.pt --imgsz 640 --epochs 75

# Train the Stage-2 pollen/varroa crop detector
python 03_model_training/train.py --dataset pollen_vs_varroa --model yolo11s.pt --imgsz 640 --epochs 75

# Rebuild the train/val/test split before training
python 03_model_training/train.py --dataset bee_vs_wasp --resplit
```

Weights and logs are saved to `03_model_training/runs/detect/<run_name>/`.

## Other Files

- `bee_wasp_prepare_and_train.py` and `pollen_varroa_prepare_and_train.py` are earlier per-dataset scripts kept for reference. Prefer `train.py` for new runs.
- See [runs/README.md](runs/README.md) for downloading previous training outputs.
