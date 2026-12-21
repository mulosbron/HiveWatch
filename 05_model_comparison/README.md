# Model Comparison

This directory contains `model_comparison.py` for comparing multiple trained YOLO checkpoints on the same random sample of labeled images.

## Usage

Edit the `CONFIG` dictionary at the top of `model_comparison.py` to set `model_paths`, `data_dir`, `num_samples`, `conf_threshold`, `iou_threshold`, and `output_dir`, then run:

```bash
python 05_model_comparison/model_comparison.py
```

The script loads each available `.pt` checkpoint, runs inference on the sampled images, computes confusion matrices and precision/recall/F1 scores, and writes comparison outputs to `CONFIG["output_dir"]`.
