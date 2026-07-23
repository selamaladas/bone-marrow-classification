import argparse
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


EPOCH_PATTERN = re.compile(
    r"loss:\s*([0-9.]+)\s*-\s*accuracy:\s*([0-9.]+)\s*-\s*"
    r"val_loss:\s*([0-9.]+)\s*-\s*val_accuracy:\s*([0-9.]+)"
)


def parse_history(log_path: Path) -> pd.DataFrame:
    rows = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = EPOCH_PATTERN.search(line)
        if not match:
            continue
        loss, accuracy, val_loss, val_accuracy = map(float, match.groups())
        rows.append(
            {
                "epoch": len(rows) + 1,
                "loss": loss,
                "accuracy": accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
    return pd.DataFrame(rows)


def export_figure(history: pd.DataFrame, output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)

    axes[0].plot(history["epoch"], history["accuracy"], marker="o", label="Training Accuracy")
    axes[0].plot(history["epoch"], history["val_accuracy"], marker="o", label="Validation Accuracy")
    axes[0].set_title(f"{title} Accuracy")
    axes[0].set_xlabel("Completed Resume Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(history["epoch"], history["loss"], marker="o", label="Training Loss")
    axes[1].plot(history["epoch"], history["val_loss"], marker="o", label="Validation Loss")
    axes[1].set_title(f"{title} Loss")
    axes[1].set_xlabel("Completed Resume Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.suptitle(f"Live training export - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export live training plots from a Keras text log.")
    parser.add_argument("--log-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default="efficientnetv2b0")
    args = parser.parse_args()

    log_path = Path(args.log_path)
    output_dir = Path(args.output_dir)
    history = parse_history(log_path)
    if history.empty:
        raise SystemExit(f"No completed epochs found in {log_path}")

    history_path = output_dir / f"{args.model_name}_live_history.csv"
    figure_path = output_dir / f"{args.model_name}_live_accuracy_loss.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(history_path, index=False)
    export_figure(history, figure_path, args.model_name)
    print(f"Exported {len(history)} completed epochs")
    print(f"History: {history_path}")
    print(f"Figure: {figure_path}")


if __name__ == "__main__":
    main()
