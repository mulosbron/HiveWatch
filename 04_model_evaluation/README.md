# Model Evaluation

This directory contains post-training evaluation scripts and saved reports from earlier 320px and 640px runs.

## Scripts

- `model_metrics.py` - Evaluates a trained YOLO model on a YOLO-formatted dataset and exports class distributions, object-size plots, IoU and error-type breakdowns, precision-recall curves, confusion matrices, and a `model_metrics.json` summary (precision, recall, and F1).
- `plot_yolo_loss_f1.py` - Reads a training run's `results.csv` and plots train/validation box, class, and DFL losses plus epoch-wise F1 into `04_model_evaluation/<run_folder>_loss_f1/` (or `--output` if provided).

Both scripts auto-discover checkpoints/logs under `03_model_training/runs/detect/` and accept CLI flags (`--dataset`, `--model`, `--split-dir`, `--output`, `--conf`, `--iou`, `--max-samples` for `model_metrics.py`; `--csv`, `--output` for `plot_yolo_loss_f1.py`):

```bash
python 04_model_evaluation/model_metrics.py --dataset bee_vs_wasp
python 04_model_evaluation/plot_yolo_loss_f1.py --csv 03_model_training/runs/detect/<run_name>/results.csv
```

## Saved Outputs

Pre-generated analysis folders live alongside the scripts:

- `bee_wasp_model_50_320_pre_analysis/` and `bee_wasp_model_50_320_pre_loss_f1/`
- `bee_wasp_model_50_640_pre_analysis/` and `bee_wasp_model_50_640_pre_loss_f1/`
- `pollen_varroa_model_50_320_pre_analysis/` and `pollen_varroa_model_50_320_pre_loss_f1/`
- `pollen_varroa_model_50_448_pre_analysis/`
- `pollen_varroa_model_50_640_pre_analysis/` and `pollen_varroa_model_50_640_pre_loss_f1/`
