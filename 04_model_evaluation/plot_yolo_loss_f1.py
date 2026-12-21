"""Plot training and validation losses and epoch-wise F1 score from YOLO logs.

Reads a run's `results.csv` (from `--csv` or auto-discovered under
`03_model_training/runs/detect/`) and writes `box_loss.png`, `class_loss.png`,
`dfl_loss.png`, and `f1_score.png` into `04_model_evaluation/<run_folder>_loss_f1/`
(or `--output` when provided).
"""

import argparse
import os
import sys
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import matplotlib.pyplot as plt

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "03_model_training", "runs", "detect"))
DEFAULT_RUN_CANDIDATES = [
    "bee_wasp_model_75_640",
    "bee_wasp_model_50_512",
    "bee_wasp_model_50_448",
    "bee_wasp_model_150_384",
    "bee_wasp_model_75_384",
]


def resolve_default_csv():
    for name in DEFAULT_RUN_CANDIDATES:
        candidate = os.path.join(RUNS_DIR, name, "results.csv")
        if os.path.isfile(candidate):
            return candidate
    if os.path.isdir(RUNS_DIR):
        for entry in sorted(os.listdir(RUNS_DIR)):
            candidate = os.path.join(RUNS_DIR, entry, "results.csv")
            if os.path.isfile(candidate):
                return candidate
    return os.path.join(RUNS_DIR, "bee_wasp_model_75_640", "results.csv")


def ensure_output_dir(csv_path, out_dir=None):
    """Create `<run_folder>_loss_f1` and return its path."""
    if out_dir is None:
        run_folder = os.path.basename(os.path.dirname(os.path.abspath(csv_path)))
        out_dir = os.path.join(CURRENT_DIR, f"{run_folder}_loss_f1")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def plot_and_save(df, x_col, series_info, title, ylabel, save_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for col, label, color in series_info:
        ax.plot(df[x_col], df[col], label=label, color=color)
    ax.set(title=title, xlabel=x_col.capitalize(), ylabel=ylabel)
    ax.legend(frameon=False)
    ax.grid(color="lightgray", linestyle="-", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot YOLO training losses and epoch-wise F1")
    parser.add_argument("--csv", default=None, help="Path to results.csv (auto-discovered if omitted)")
    parser.add_argument("--output", default=None, help="Output directory for PNG plots")
    args = parser.parse_args()

    csv_path = args.csv or resolve_default_csv()
    if not os.path.isfile(csv_path):
        print(f"[ERROR] CSV not found: {csv_path}")
        sys.exit(1)

    out_dir = ensure_output_dir(csv_path, args.output)
    print(f"[INFO] Reading CSV: {csv_path}")
    print(f"[INFO] Saving plots to: {out_dir}")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    plot_and_save(
        df, "epoch",
        [("train/box_loss", "Train Box Loss", "blue"),
         ("val/box_loss",   "Val Box Loss",   "orange")],
        "Box Loss", "Loss",
        os.path.join(out_dir, "box_loss.png")
    )

    plot_and_save(
        df, "epoch",
        [("train/cls_loss", "Train Class Loss", "blue"),
         ("val/cls_loss",   "Val Class Loss",   "orange")],
        "Class Loss", "Loss",
        os.path.join(out_dir, "class_loss.png")
    )

    plot_and_save(
        df, "epoch",
        [("train/dfl_loss", "Train DFL Loss", "blue"),
         ("val/dfl_loss",   "Val DFL Loss",   "orange")],
        "DFL Loss", "Loss",
        os.path.join(out_dir, "dfl_loss.png")
    )

    p = df["metrics/precision(B)"]
    r = df["metrics/recall(B)"]
    df["F1"] = 2 * (p * r) / (p + r + 1e-8)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(df["epoch"], df["F1"], label="F1 Score", color="teal",
            linewidth=2, marker="o")
    ax.set(title="Epoch-wise F1 Score", xlabel="Epoch", ylabel="F1 Score")
    ax.set_ylim(0, 1)
    ax.set_xlim(1, df["epoch"].max())
    ax.grid(color="lightgray", linestyle="-", linewidth=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "f1_score.png"), dpi=300)
    plt.close(fig)

    print("[INFO] All plots saved (not displayed).")

if __name__ == "__main__":
    main()
