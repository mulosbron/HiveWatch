# HiveWatch

HiveWatch is a computer vision pipeline for monitoring beehives from a top-down entrance camera. It detects bees and wasps in images and video, counts bees entering and leaving across a virtual entrance line, triggers alerts when wasps stay in frame, and supports an optional Stage-2 pass that crops each detected bee at native resolution to inspect for pollen loads and varroa mites.

## Visual Showcase

### ByteTrack Video Tracking (4x2 Grid - All 8 Sample Videos)

![HiveWatch ByteTrack Video Tracking 4x2 Grid](docs/assets/video_tracking_grid.gif)

*Top row: `bee1`, `bee2`, `bee3`, `beevswasp`. Bottom row: `wasp1`, `wasp2`, `wasp3`, `wasp4`. Tracked with `07_video_tracking/video_tracker.py` (Ultralytics ByteTrack, bounded motion trails, virtual entrance line counter, and persistent wasp alerts).*

### Ensemble Analysis with Pollen and Varroa (4x3 Grid)

![HiveWatch Ensemble Detection with Pollen and Varroa](docs/assets/image_ensemble_grid.jpg)

*Top two rows: weighted-average ensemble of `bee_wasp_model_75_640`, `bee_wasp_model_50_512` and `bee_wasp_model_50_448` (`--mode ensemble`, `conf=0.45`). A box is kept only when models holding at least half of the ensemble weight agree on it, and a bee box and a wasp box on the same insect are resolved in favour of the stronger one. Bottom row: the Stage-2 cascade (`--pv-model pollen_varroa_model_50_448_pre`), where every detected bee is cropped at native resolution and searched for pollen loads (blue) and varroa mites (red).*

## Pipeline Overview

Each stage lives in its own numbered directory:

- `00_datasets/` - Source links, metadata, and helper files for the raw datasets (`BeeDataset`, `BeeOrWasp`, and `BeeImage`).
- `01_data_visualization/` - Exploratory analysis of `BeeDataset/data.json` with `analyze_bee_dataset.py` and sample grids in `analysis_results/`.
- `02_custom_dataset/` - YOLO-formatted datasets (`bee_vs_wasp_yolo/`, `pollen_vs_varroa_yolo/`) and preparation scripts for validation, deduplication, renaming, background cleanup, and label checks.
- `03_model_training/` - Unified native-resolution YOLO trainer (`train.py`) with deterministic 70/20/10 splits and top-down hive-entrance augmentation, plus pretrained base weights and `runs/`.
- `04_model_evaluation/` - Post-training analysis (`model_metrics.py`) and loss/F1 plotting (`plot_yolo_loss_f1.py`) with saved reports and figures for earlier runs.
- `05_model_comparison/` - Multi-model evaluation script (`model_comparison.py`) that compares checkpoints on the same images from the held-out `yolo_dataset/test` split (`--split`).
- `06_image_tracking/` - Image inference tool (`image_ensemble_detector.py`) supporting single-model and weighted-ensemble modes plus optional Stage-2 pollen/varroa inspection.
- `07_video_tracking/` - ByteTrack video tracker (`video_tracker.py`) with IN/OUT crossing counts, persistent wasp threat alerts, bounded motion trails, and JSON telemetry.

## Installation

Install Python dependencies from the repository root:

```bash
pip install -r requirements.txt
```

`requirements.txt` installs `ultralytics>=8.3.0`, `lap>=0.5.12` (required by ByteTrack), `opencv-python`, `numpy`, `matplotlib`, `seaborn`, `pandas`, `tqdm`, `scikit-learn`, `pillow`, `pyyaml`, and `requests`.

Pre-trained run artifacts are large and are not committed to Git. See [03_model_training/runs/README.md](03_model_training/runs/README.md) for the download link, or train a model locally with `train.py`.

## Quick Usage

### 1. Train a YOLO model

`train.py` trains directly on native-resolution images and creates a deterministic 70/20/10 train/val/test split under `02_custom_dataset/<dataset>/yolo_dataset/`. If `last.pt` already exists for the run name, training resumes automatically.

```bash
python 03_model_training/train.py --dataset bee_vs_wasp --model yolo11s.pt --imgsz 640 --epochs 75
```

Pass `--dataset pollen_vs_varroa` for the Stage-2 crop detector, or `--resplit` to rebuild the train/val/test split.

### 2. Run image detection

Run single-model inference on `06_image_tracking/source_images` and save annotated images plus `detection_summary.json` to `06_image_tracking/results`:

```bash
python 06_image_tracking/image_ensemble_detector.py --mode single --conf 0.45
```

Use `--mode ensemble` to average detections across available `bee_wasp_*` checkpoints, or pass `--pv-model <path/to/best.pt>` to run Stage-2 pollen/varroa detection on each bee crop.

### 3. Track hive-entrance video

Track a folder of videos (or a single file) with ByteTrack and write annotated `.mp4` outputs plus `tracking_summary.json` to `07_video_tracking/results`:

```bash
python 07_video_tracking/video_tracker.py --source 07_video_tracking/source_videos --conf 0.45
```

Common flags:

- `--line-pos 0.5` sets the vertical position of the entrance line as a fraction of frame height.
- `--wasp-alert-frames 3` sets how many consecutive frames with a wasp trigger an alert.
- `--pv-model <path/to/best.pt>` enables Stage-2 pollen/varroa inspection on tracked bee crops.
- `--max-frames 300` caps processing per video for quick checks (`0` processes the full video).

## Architecture Highlights

- **Native-resolution training and top-down augmentation:** `03_model_training/train.py` trains directly on source-resolution images without offline blurring or tiny downscaling. Because bees enter and exit from any angle under an overhead camera, training enables full rotation (`degrees=180.0`), vertical and horizontal flips (`flipud=0.5`, `fliplr=0.5`), mosaic (`1.0`), mixup (`0.15`), and cosine learning rate scheduling with early stopping (`patience=15`).
- **Single-load ByteTrack video pipeline:** `07_video_tracking/video_tracker.py` loads the YOLO weights once per batch, resets predictor state cleanly between videos, stores motion trails in fixed-length deques (`--trail-len`, default `25`), and evicts stale track IDs every 60 frames so memory stays bounded on long streams.
- **Hysteresis entrance counter and wasp alert:** A bee counts as `IN` or `OUT` only after moving across a +/-6 pixel dead zone around `line_y`. Wasp alerts fire after `--wasp-alert-frames` consecutive frames containing a wasp detection, reducing single-frame false alarms.
- **Optional Stage-2 crop cascade:** Both `image_ensemble_detector.py` and `video_tracker.py` accept `--pv-model` to crop each detected bee at native frame resolution and run a separate pollen/varroa detector on that crop.

## Evaluation & Model Comparison

| Confusion Matrix (Bee vs Wasp) | Multi-Model Comparison |
| :---: | :---: |
| ![Confusion Matrix](04_model_evaluation/bee_wasp_model_50_320_pre_analysis/confusion_matrix.png) | ![Metrics Comparison](05_model_comparison/bee_vs_wasp_model_comparison_results/metrics_comparison.png) |

| Confusion Matrix (Pollen vs Varroa, `50_448_pre`) | Multi-Model Comparison (Pollen vs Varroa) |
| :---: | :---: |
| ![Pollen vs Varroa Confusion Matrix](04_model_evaluation/pollen_varroa_model_50_448_pre_analysis/confusion_matrix.png) | ![Pollen vs Varroa Metrics Comparison](05_model_comparison/pollen_vs_varroa_model_comparison_results/metrics_comparison.png) |

Pollen vs Varroa on the held-out test split (777 images, `conf=0.45`):

| Model | Precision | Recall | F1 | Class accuracy | Inference (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pollen_varroa_model_50_320_pre` | 0.85 | 0.24 | 0.38 | 1.00 | 76 ms |
| `pollen_varroa_model_50_448_pre` | 0.84 | 0.29 | **0.43** | 1.00 | 123 ms |
| `pollen_varroa_model_50_640_pre` | 0.80 | 0.18 | 0.29 | 1.00 | 247 ms |

*When a pollen load or mite is found it is almost always the right class, but most of them are still missed (recall 0.18 to 0.29), so the Stage-2 counts should be read as a lower bound. `50_448_pre` is the best trade-off and is the model used in the showcase grid above.*

Full per-model evaluation plots and comparison tables are stored under `04_model_evaluation/` and `05_model_comparison/`.

## License

See [LICENSE](LICENSE) for terms.
