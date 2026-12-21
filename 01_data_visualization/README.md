# Data Visualization

This directory holds `analyze_bee_dataset.py` and its generated sample grids in `analysis_results/`.

## What `analyze_bee_dataset.py` Does

1. Loads `00_datasets/BeeDataset/data.json`.
2. Filters out entries flagged with `cooling`.
3. Counts images across all combinations of `wasp`, `varroa`, and `pollen`.
4. Saves sample image grids for each populated group into `analysis_results/` (`none.png`, `only_pollen.png`, `only_varroa.png`, `only_wasp.png`, `varroa_pollen.png`).

Run it from the repository root:

```bash
python 01_data_visualization/analyze_bee_dataset.py
```

## Recorded Statistical Summary

- **All three features present:** 0
- **Pairs of features:**
  - Wasp + Varroa: 0
  - Varroa + Pollen: 1
  - Wasp + Pollen: 0
- **Single features:**
  - Wasp: 949
  - Varroa: 1200
  - Pollen: 941
- **No features present:** 3258
