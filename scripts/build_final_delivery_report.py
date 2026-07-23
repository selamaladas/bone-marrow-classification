from __future__ import annotations

import html
import shutil
from pathlib import Path

import pandas as pd


PACKAGE_DIR = Path("results") / "FINAL_PROJECT_RESULTS"
SECONDARY_DIR = PACKAGE_DIR / "secondary_experiments"

MODELS = [
    ("custom_cnn", "BM-CustomNet"),
    ("mobilenetv2", "MobileNetV2"),
    ("efficientnetb0", "EfficientNetB0"),
    ("efficientnetv2b0", "EfficientNetV2B0"),
    ("resnet50", "ResNet50"),
    ("resnet101", "ResNet101"),
    ("densenet121", "DenseNet121"),
    ("vgg16", "VGG16"),
    ("vgg19", "VGG19"),
    ("inceptionv3", "InceptionV3"),
    ("xception", "Xception"),
]


def latest(pattern: str) -> Path | None:
    matches = sorted(Path("results").glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def copy_secondary_outputs() -> dict[str, Path]:
    SECONDARY_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {}
    sources = {
        "ablation_tests.csv": latest("*ablasyon_testleri*/ablasyon_testleri_ozeti.csv"),
        "cross_validation_folds.csv": latest("*cross_validation*/cross_validation_folds.csv"),
        "cross_validation_mean_std.csv": latest("*cross_validation*/cross_validation_mean_std.csv"),
        "parameter_optimization_summary.csv": latest("*parametre_optimizasyonu*/parametre_optimizasyonu_ozeti.csv"),
        "parameter_optimization_best_values.csv": latest(
            "*parametre_optimizasyonu*/parametre_optimizasyonu_en_iyi_degerler.csv"
        ),
    }
    for target_name, source in sources.items():
        if source and source.exists():
            target = SECONDARY_DIR / target_name
            shutil.copy2(source, target)
            outputs[target_name] = target
    return outputs


def csv_to_markdown(path: Path, max_rows: int | None = None) -> str:
    if not path.exists():
        return "_Missing file._"
    frame = pd.read_csv(path)
    if max_rows is not None:
        frame = frame.head(max_rows)
    if frame.empty:
        return "_Empty table._"

    headers = [str(column) for column in frame.columns]
    rows = []
    rows.append("| " + " | ".join(headers) + " |")
    rows.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in frame.iterrows():
        values = [str(row[column]).replace("|", "/") for column in frame.columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def csv_to_html(path: Path, max_rows: int | None = None) -> str:
    if not path.exists():
        return "<p><em>Missing file.</em></p>"
    frame = pd.read_csv(path)
    if max_rows is not None:
        frame = frame.head(max_rows)
    return frame.to_html(index=False, classes="data-table", border=0)


def relative(path: Path) -> str:
    return path.relative_to(PACKAGE_DIR).as_posix()


def build_markdown() -> str:
    comparison = PACKAGE_DIR / "final_model_comparison.csv"
    audit = PACKAGE_DIR / "final_package_audit.csv"
    stats = PACKAGE_DIR / "statistical_analysis.csv"
    ablation = SECONDARY_DIR / "ablation_tests.csv"
    cv_folds = SECONDARY_DIR / "cross_validation_folds.csv"
    cv_stats = SECONDARY_DIR / "cross_validation_mean_std.csv"
    optimization = SECONDARY_DIR / "parameter_optimization_best_values.csv"

    lines = [
        "# Bone Marrow Cell Classification - Final Evidence Report",
        "",
        "## Main Contributions",
        "",
        "- A deep learning based bone marrow cell classification system was developed.",
        "- 10 different CNN and transfer learning models were compared.",
        "- A custom CNN architecture named BM-CustomNet was proposed using Conv2D, BatchNormalization and Dropout layers.",
        "- Accuracy/loss graphs, confusion matrices and ROC curves were generated for each model.",
        "- Statistical analysis, cross validation, hyperparameter optimization and ablation tests were performed.",
        "- The best model was integrated into a Streamlit web application for clinical decision support.",
        "",
        "## Final Model Checklist",
        "",
        csv_to_markdown(audit),
        "",
        "## 10-Model Comparison",
        "",
        csv_to_markdown(comparison),
        "",
        "## Statistical Analysis",
        "",
        csv_to_markdown(stats),
        "",
        "## Ablation Tests - BM-CustomNet",
        "",
        csv_to_markdown(ablation),
        "",
        "## Cross Validation",
        "",
        "### Folds",
        "",
        csv_to_markdown(cv_folds),
        "",
        "### Mean and Standard Deviation",
        "",
        csv_to_markdown(cv_stats),
        "",
        "## Parameter Optimization",
        "",
        csv_to_markdown(optimization),
        "",
        "## Per-Model Evidence",
        "",
    ]

    for model_key, display_name in MODELS:
        model_dir = PACKAGE_DIR / model_key
        lines.extend(
            [
                f"### {display_name}",
                "",
                f"- Accuracy/Loss graph: `{relative(model_dir / f'{model_key}_accuracy_loss.png')}`",
                f"- Confusion matrix: `{relative(model_dir / f'{model_key}_confusion_matrix.png')}`",
                f"- ROC curve: `{relative(model_dir / f'{model_key}_roc_curves.png')}`",
                f"- Classification report: `{relative(model_dir / f'{model_key}_classification_report.csv')}`",
                f"- Model summary: `{relative(model_dir / f'{model_key}_model_summary.csv')}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Web Application Evidence",
            "",
            "The Streamlit web application includes patient and doctor information, image upload, predicted cell type, confidence, top-5 predictions, risk level, Grad-CAM heatmap, PDF report, case history and model results page.",
            "",
            "Local URL used during verification:",
            "",
            "```text",
            "http://localhost:8502",
            "```",
            "",
            "## Important Note",
            "",
            "This package is a complete evidence package generated on CPU. Some heavy models were trained with small sample and epoch settings to produce all required proof files. For thesis-grade performance, the same pipeline should be rerun with more epochs, more samples per class and preferably a GPU.",
            "",
        ]
    )
    return "\n".join(lines)


def build_html() -> str:
    comparison = PACKAGE_DIR / "final_model_comparison.csv"
    audit = PACKAGE_DIR / "final_package_audit.csv"
    stats = PACKAGE_DIR / "statistical_analysis.csv"
    ablation = SECONDARY_DIR / "ablation_tests.csv"
    cv_folds = SECONDARY_DIR / "cross_validation_folds.csv"
    cv_stats = SECONDARY_DIR / "cross_validation_mean_std.csv"
    optimization = SECONDARY_DIR / "parameter_optimization_best_values.csv"

    model_sections = []
    for model_key, display_name in MODELS:
        model_dir = Path(model_key)
        model_sections.append(
            f"""
            <section>
              <h3>{html.escape(display_name)}</h3>
              <div class="grid">
                <figure><img src="{model_dir / f'{model_key}_accuracy_loss.png'}"><figcaption>Accuracy / Loss</figcaption></figure>
                <figure><img src="{model_dir / f'{model_key}_confusion_matrix.png'}"><figcaption>Confusion Matrix</figcaption></figure>
                <figure><img src="{model_dir / f'{model_key}_roc_curves.png'}"><figcaption>ROC Curve</figcaption></figure>
              </div>
              <p>
                <a href="{model_dir / f'{model_key}_classification_report.csv'}">Classification Report</a> |
                <a href="{model_dir / f'{model_key}_metrics.csv'}">Metrics</a> |
                <a href="{model_dir / f'{model_key}_model_summary.csv'}">Model Summary</a>
              </p>
            </section>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Bone Marrow Cell Classification - Final Evidence Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #1b1d24; background: #f7f8fb; }}
    h1, h2, h3 {{ color: #14213d; }}
    section {{ background: #fff; border: 1px solid #d8dce6; border-radius: 8px; padding: 18px; margin: 18px 0; }}
    .data-table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }}
    .data-table th, .data-table td {{ border: 1px solid #d8dce6; padding: 7px 9px; text-align: left; }}
    .data-table th {{ background: #edf1f7; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
    figure {{ margin: 0; }}
    img {{ max-width: 100%; border: 1px solid #d8dce6; border-radius: 6px; background: white; }}
    figcaption {{ font-size: 12px; color: #555; margin-top: 5px; }}
    code {{ background: #edf1f7; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Bone Marrow Cell Classification - Final Evidence Report</h1>
  <section>
    <h2>Main Contributions</h2>
    <ul>
      <li>A deep learning based bone marrow cell classification system was developed.</li>
      <li>10 different CNN and transfer learning models were compared.</li>
      <li>A custom CNN architecture named BM-CustomNet was proposed using Conv2D, BatchNormalization and Dropout layers.</li>
      <li>Accuracy/loss graphs, confusion matrices and ROC curves were generated for each model.</li>
      <li>Statistical analysis, cross validation, hyperparameter optimization and ablation tests were performed.</li>
      <li>The best model was integrated into a Streamlit web application for clinical decision support.</li>
    </ul>
  </section>
  <section><h2>Final Model Checklist</h2>{csv_to_html(audit)}</section>
  <section><h2>10-Model Comparison</h2>{csv_to_html(comparison)}</section>
  <section><h2>Statistical Analysis</h2>{csv_to_html(stats)}</section>
  <section><h2>Ablation Tests - BM-CustomNet</h2>{csv_to_html(ablation)}</section>
  <section><h2>Cross Validation - Folds</h2>{csv_to_html(cv_folds)}</section>
  <section><h2>Cross Validation - Mean / Std</h2>{csv_to_html(cv_stats)}</section>
  <section><h2>Parameter Optimization</h2>{csv_to_html(optimization)}</section>
  <h2>Per-Model Evidence</h2>
  {''.join(model_sections)}
  <section>
    <h2>Web Application Evidence</h2>
    <p>The Streamlit web application includes patient and doctor information, image upload, predicted cell type, confidence, top-5 predictions, risk level, Grad-CAM heatmap, PDF report, case history and model results page.</p>
    <p>Verified local URL: <code>http://localhost:8502</code></p>
  </section>
  <section>
    <h2>Important Note</h2>
    <p>This package is a complete evidence package generated on CPU. Some heavy models were trained with small sample and epoch settings to produce all required proof files. For thesis-grade performance, rerun the same pipeline with more epochs, more samples per class and preferably a GPU.</p>
  </section>
</body>
</html>
"""


def main() -> None:
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    copy_secondary_outputs()
    markdown = build_markdown()
    html_report = build_html()
    (PACKAGE_DIR / "FINAL_EVIDENCE_REPORT.md").write_text(markdown, encoding="utf-8")
    (PACKAGE_DIR / "FINAL_EVIDENCE_REPORT.html").write_text(html_report, encoding="utf-8")
    print(PACKAGE_DIR / "FINAL_EVIDENCE_REPORT.md")
    print(PACKAGE_DIR / "FINAL_EVIDENCE_REPORT.html")


if __name__ == "__main__":
    main()
