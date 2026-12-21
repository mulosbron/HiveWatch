# Model Evaluation

This directory contains post-training evaluation scripts and saved reports from earlier 320px and 640px runs.

## Scripts

- `model_metrics.py` - Evaluates a trained YOLO model on a YOLO-formatted dataset and exports class distributions, object-size plots, IoU and error-type breakdowns, precision-recall curves, confusion matrices, and a `model_metrics.json` summary (precision, recall, and F1).
- `plot_yolo_loss_f1.py` - Reads a training run's `results.csv` and plots train/validation box, class, and DFL losses plus epoch-wise F1 into `<run_folder>_loss_f1/` in the current working directory.

Both scripts read the target dataset and checkpoint paths from the `CONFIG` dictionary near the top of the file. Update `CONFIG` before running against a new checkpoint:

```bash
python 04_model_evaluation/model_metrics.py
python 04_model_evaluation/plot_yolo_loss_f1.py
```

## Saved Outputs

Pre-generated analysis folders live alongside the scripts:

- `bee_wasp_model_50_320_pre_analysis/` and `bee_wasp_model_50_320_pre_loss_f1/`
- `bee_wasp_model_50_640_pre_analysis/` and `bee_wasp_model_50_640_pre_loss_f1/`
- `pollen_varroa_model_50_320_pre_analysis/` and `pollen_varroa_model_50_320_pre_loss_f1/`
- `pollen_varroa_model_50_640_pre_analysis/` and `pollen_varroa_model_50_640_pre_loss_f1/`
