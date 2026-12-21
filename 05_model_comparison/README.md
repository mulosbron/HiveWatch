# Model Comparison

This directory contains `model_comparison.py` for comparing multiple trained YOLO checkpoints on the same random sample of labeled images.

## Usage

`model_comparison.py` auto-discovers checkpoints under `03_model_training/runs/detect/` and configures evaluation via CLI flags (`--dataset`, `--models`, `--split`, `--num-samples`, `--conf`, `--iou`, `--output`):

```bash
python 05_model_comparison/model_comparison.py --dataset bee_vs_wasp --split test --num-samples 500
```

The script loads each available `.pt` checkpoint, runs inference on the sampled images, computes confusion matrices and precision/recall/F1 scores, and writes comparison outputs to `05_model_comparison/<dataset>_model_comparison_results/` (or `--output` when provided).
