import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classes import CLASS_FULL_NAMES, CLASS_NAMES, EXPECTED_CLASS_COUNTS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(data_dir: Path) -> pd.DataFrame:
    rows = []
    class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}

    for path in data_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label = next((part for part in path.parts if part in class_to_index), None)
        if label is None:
            continue

        rows.append(
            {
                "path": str(path),
                "class_code": label,
                "class_name": CLASS_FULL_NAMES[label],
                "class_index": class_to_index[label],
            }
        )

    if not rows:
        raise ValueError(
            "Goruntu bulunamadi. Once Kaggle veri setini `data/raw/bone-marrow-cell-classification` "
            "altina indirin."
        )

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    observed = df["class_code"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    rows = []
    total = int(observed.sum())

    for class_code in CLASS_NAMES:
        count = int(observed[class_code])
        expected = EXPECTED_CLASS_COUNTS.get(class_code)
        rows.append(
            {
                "class_code": class_code,
                "class_name": CLASS_FULL_NAMES[class_code],
                "image_count": count,
                "dataset_percent": round((count / total) * 100, 4) if total else 0.0,
                "expected_count": expected,
                "matches_expected": count == expected if expected is not None else None,
            }
        )

    return pd.DataFrame(rows)


def save_distribution_plot(summary: pd.DataFrame, output_dir: Path) -> None:
    plot_df = summary.sort_values("image_count", ascending=True)
    plt.figure(figsize=(12, 8))
    plt.barh(plot_df["class_code"], plot_df["image_count"], color="#3b82f6")
    plt.title("Bone Marrow Cell Dataset Class Distribution")
    plt.xlabel("Image Count")
    plt.ylabel("Class")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=220)
    plt.close()


def save_sample_grid(df: pd.DataFrame, output_dir: Path, max_classes: int = 21) -> None:
    samples = []
    for class_code in CLASS_NAMES[:max_classes]:
        class_rows = df[df["class_code"] == class_code]
        if class_rows.empty:
            continue
        samples.append(class_rows.iloc[0])

    if not samples:
        return

    cols = 7
    rows = (len(samples) + cols - 1) // cols
    plt.figure(figsize=(14, rows * 2.2))

    for index, row in enumerate(samples, start=1):
        image = Image.open(row["path"]).convert("RGB")
        plt.subplot(rows, cols, index)
        plt.imshow(image)
        plt.title(row["class_code"])
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "sample_grid.png", dpi=220)
    plt.savefig(output_dir / "samples.png", dpi=220)
    plt.close()


def inspect_dataset(data_dir: Path, output_dir: Path, write_manifest: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = collect_images(data_dir)
    summary = summarize(df)

    summary.to_csv(output_dir / "class_distribution.csv", index=False)
    save_distribution_plot(summary, output_dir)
    save_sample_grid(df, output_dir)

    if write_manifest:
        df.to_csv(output_dir / "dataset_manifest.csv", index=False)
    df.to_csv(output_dir / "manifest.csv", index=False)

    total = int(summary["image_count"].sum())
    missing = summary[summary["image_count"] == 0]["class_code"].tolist()
    print(f"Toplam goruntu: {total}")
    print(f"Sinif sayisi: {(summary['image_count'] > 0).sum()} / {len(CLASS_NAMES)}")
    print(f"Ciktilar: {output_dir}")
    if missing:
        print(f"Eksik siniflar: {', '.join(missing)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Veri seti dagilimini ve orneklerini raporlar.")
    parser.add_argument("--data-dir", default="data/raw/bone-marrow-cell-classification")
    parser.add_argument("--output-dir", default="results/eda")
    parser.add_argument("--write-manifest", action="store_true")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    try:
        inspect_dataset(Path(args.data_dir), Path(args.output_dir), args.write_manifest)
    except Exception as exc:
        print(f"Hata: {exc}")
        raise SystemExit(1) from exc
