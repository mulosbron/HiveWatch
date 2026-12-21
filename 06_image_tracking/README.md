# Image Detection

This directory contains `image_ensemble_detector.py` for running bee and wasp detection on still images, either with a single model or a weighted ensemble of trained checkpoints. It also supports an optional Stage-2 pass that crops each detected bee at native resolution and runs a separate pollen/varroa detector on the crop.

## Behavior

- In `single` mode (default), loads the first available checkpoint from `DEFAULT_BEE_MODELS` (`bee_wasp_model_75_640`, `bee_wasp_model_50_512`, `bee_wasp_model_50_448`) under `03_model_training/runs/detect/`.
- In `ensemble` mode, merges predictions from all available checkpoints (or those passed via `--models`) using IoU-based weighted averaging.
- Reads images from `--input` (default: `06_image_tracking/source_images`).
- Writes annotated images and `detection_summary.json` to `--output` (default: `06_image_tracking/results`).

## Usage

```bash
# Single-model detection on default sample images
python 06_image_tracking/image_ensemble_detector.py --mode single --conf 0.45

# Weighted ensemble across available bee/wasp checkpoints
python 06_image_tracking/image_ensemble_detector.py --mode ensemble --conf 0.45 --iou 0.25

# Explicit model(s) plus optional Stage-2 pollen/varroa crop model
python 06_image_tracking/image_ensemble_detector.py --models path/to/best.pt --pv-model path/to/pv_best.pt --pv-conf 0.45
```
