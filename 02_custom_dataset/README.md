# Custom Dataset

This directory contains the YOLO-formatted datasets consumed by `03_model_training/train.py`, plus utility scripts used to assemble and clean them.

## Layout

- `bee_vs_wasp_yolo/` - Bee vs wasp images and YOLO labels (`classes.txt` defines the class map).
- `pollen_vs_varroa_yolo/` - Pollen vs varroa images and YOLO labels for optional Stage-2 bee-crop inspection.
- `scripts/` - Helper scripts for dataset maintenance:
  - Missing-label and split checks: `00_images_not_in_yolo_set.py`, `01_labelling_missing_images.py`, `dataset_errors.py`, `label_counter_wip.py`
  - Image discovery, copying, and renaming: `02_image_search_copy.py`, `image_scraper.py`, `rename_images.py`
  - Deduplication and cleanup: `03_compare_and_delete.py`, `delete_backgrounds.py`, `process_duplicate_images.py`
  - Image stats and prep: `avg_max_dim.py`, `prepare_background_images.py`, `process_bee_images.py`

When `03_model_training/train.py` runs, it writes a deterministic 70/20/10 split and `dataset.yaml` into `<dataset>/yolo_dataset/`.
