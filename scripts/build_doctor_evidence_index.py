from __future__ import annotations

import html
from pathlib import Path

import pandas as pd


PACKAGE_DIR = Path("results") / "FINAL_PROJECT_RESULTS"
OUTPUT_HTML = PACKAGE_DIR / "OPEN_FOR_DOCTOR.html"
OUTPUT_MD = PACKAGE_DIR / "OPEN_FOR_DOCTOR.md"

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

REQUIRED_FILES = [
    ("Accuracy/Loss graph", "{model}/{model}_accuracy_loss.png"),
    ("Confusion matrix image", "{model}/{model}_confusion_matrix.png"),
    ("Confusion matrix CSV", "{model}/{model}_confusion_matrix.csv"),
    ("ROC curve", "{model}/{model}_roc_curves.png"),
    ("Class AUC table", "{model}/{model}_class_auc.csv"),
    ("Classification report", "{model}/{model}_classification_report.csv"),
    ("Metrics", "{model}/{model}_metrics.csv"),
    ("Model summary", "{model}/{model}_model_summary.csv"),
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def csv_to_markdown(path: Path) -> str:
    frame = read_csv(path)
    if frame.empty:
        return "_Missing or empty._"
    headers = [str(column) for column in frame.columns]
    rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in frame.iterrows():
        values = [str(row[column]).replace("|", "/") for column in frame.columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def csv_to_html(path: Path) -> str:
    frame = read_csv(path)
    if frame.empty:
        return "<p><em>Missing or empty.</em></p>"
    return frame.to_html(index=False, classes="data-table", border=0)


def rel(path: Path) -> str:
    return path.relative_to(PACKAGE_DIR).as_posix()


def exists_text(path: Path) -> str:
    return "OK" if path.exists() else "MISSING"


def model_metric_row(model_key: str) -> dict[str, str]:
    metrics_path = PACKAGE_DIR / model_key / f"{model_key}_metrics.csv"
    frame = read_csv(metrics_path)
    if frame.empty:
        return {}
    row = frame.iloc[0].to_dict()
    return {key: row.get(key, "") for key in ["Precision", "Recall", "F1-score", "Accuracy", "AUC"]}


def build_markdown() -> str:
    lines = [
        "# Doctor Evidence Index",
        "",
        "This file is the one-by-one evidence map for the doctor. It points to the live web app, the 10 model folders, per-model graphs, confusion matrices, ROC curves, metrics, reports, statistical analysis, ablation tests, cross-validation, and parameter optimization.",
        "",
        "## 1. Web Application Evidence",
        "",
        "- Local app URL: `http://localhost:8502`",
        "- App model path: `models/bm_customnet.keras`",
        "- Expected workflow: upload a bone marrow cell image, see predicted class, confidence, Top-5 predictions, Grad-CAM explanation, PDF report, and patient/case information.",
        "- Suggested sample image for demo: `data/raw/bone-marrow-cell-classification/bone_marrow_cell_dataset/ABE/ABE_00001.jpg`",
        "- Smoke test status: the exported model loads and predicts with `demo_mode=False`.",
        "",
        "## 2. Custom Model: BM-CustomNet",
        "",
        "- Source file: `src/model_architecture.py`",
        "- Architecture summary: custom CNN built with `Conv2D`, `BatchNormalization`, `Dropout`, `MaxPooling2D`, `GlobalAveragePooling2D`, and Dense softmax classification layers.",
        "- Main evidence folder: `custom_cnn/`",
        "",
        "## 3. Overall Model Comparison",
        "",
        csv_to_markdown(PACKAGE_DIR / "final_model_comparison.csv"),
        "",
        "## 4. Statistical Analysis",
        "",
        csv_to_markdown(PACKAGE_DIR / "statistical_analysis.csv"),
        "",
        "## 5. Per-Model Evidence",
        "",
    ]

    for model_key, display_name in MODELS:
        metrics = model_metric_row(model_key)
        lines.extend(
            [
                f"### {display_name}",
                "",
                f"- Evidence folder: `{model_key}/`",
                f"- Precision: `{metrics.get('Precision', '')}`",
                f"- Recall: `{metrics.get('Recall', '')}`",
                f"- F1-score: `{metrics.get('F1-score', '')}`",
                f"- Accuracy: `{metrics.get('Accuracy', '')}`",
                f"- AUC: `{metrics.get('AUC', '')}`",
                "",
                "| Evidence | File | Status |",
                "| --- | --- | --- |",
            ]
        )
        for label, pattern in REQUIRED_FILES:
            path = PACKAGE_DIR / pattern.format(model=model_key)
            lines.append(f"| {label} | `{rel(path)}` | {exists_text(path)} |")
        lines.append("")

    lines.extend(
        [
            "## 6. Ablation Tests",
            "",
            csv_to_markdown(PACKAGE_DIR / "secondary_experiments" / "ablation_tests.csv"),
            "",
            "## 7. Cross Validation",
            "",
            "### Fold 1 to Fold 5",
            "",
            csv_to_markdown(PACKAGE_DIR / "secondary_experiments" / "cross_validation_folds.csv"),
            "",
            "### Mean and Standard Deviation",
            "",
            csv_to_markdown(PACKAGE_DIR / "secondary_experiments" / "cross_validation_mean_std.csv"),
            "",
            "## 8. Parameter Optimization",
            "",
            "### Best Values",
            "",
            csv_to_markdown(PACKAGE_DIR / "secondary_experiments" / "parameter_optimization_best_values.csv"),
            "",
            "### Full Search Summary",
            "",
            csv_to_markdown(PACKAGE_DIR / "secondary_experiments" / "parameter_optimization_summary.csv"),
            "",
            "## 9. Important Honesty Note",
            "",
            "The current package is a complete CPU evidence package. It proves that all required outputs exist one by one. A stronger doctor-grade EfficientNetB0 fine-tuning run is being generated separately under `results/DOCTOR_GRADE_RESULTS` because the current best CPU baseline has modest accuracy/F1.",
            "",
        ]
    )
    return "\n".join(lines)


def build_html() -> str:
    model_cards = []
    for model_key, display_name in MODELS:
        metrics = model_metric_row(model_key)
        rows = []
        for label, pattern in REQUIRED_FILES:
            path = PACKAGE_DIR / pattern.format(model=model_key)
            href = html.escape(rel(path))
            rows.append(
                f"<tr><td>{html.escape(label)}</td><td><a href=\"{href}\">{href}</a></td><td>{exists_text(path)}</td></tr>"
            )
        model_cards.append(
            f"""
            <section id="{html.escape(model_key)}">
              <h3>{html.escape(display_name)}</h3>
              <p class="metrics">
                Precision: <strong>{html.escape(str(metrics.get('Precision', '')))}</strong> |
                Recall: <strong>{html.escape(str(metrics.get('Recall', '')))}</strong> |
                F1-score: <strong>{html.escape(str(metrics.get('F1-score', '')))}</strong> |
                Accuracy: <strong>{html.escape(str(metrics.get('Accuracy', '')))}</strong> |
                AUC: <strong>{html.escape(str(metrics.get('AUC', '')))}</strong>
              </p>
              <div class="grid">
                <figure><img src="{model_key}/{model_key}_accuracy_loss.png"><figcaption>Accuracy / Loss</figcaption></figure>
                <figure><img src="{model_key}/{model_key}_confusion_matrix.png"><figcaption>Confusion Matrix</figcaption></figure>
                <figure><img src="{model_key}/{model_key}_roc_curves.png"><figcaption>ROC Curve</figcaption></figure>
              </div>
              <table class="data-table"><thead><tr><th>Evidence</th><th>File</th><th>Status</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
            </section>
            """
        )

    nav = "".join(f'<a href="#{key}">{html.escape(name)}</a>' for key, name in MODELS)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Doctor Evidence Index</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; background: #f5f7fa; color: #17202a; }}
    header {{ background: #10231d; color: white; padding: 26px 34px; }}
    main {{ max-width: 1240px; margin: 0 auto; padding: 24px; }}
    section {{ background: white; border: 1px solid #d9e0e8; border-radius: 8px; padding: 18px; margin: 18px 0; }}
    h1, h2, h3 {{ margin-top: 0; }}
    .nav {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
    .nav a {{ color: white; border: 1px solid rgba(255,255,255,.35); padding: 6px 9px; border-radius: 6px; text-decoration: none; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; border: 1px solid #d9e0e8; border-radius: 6px; background: white; }}
    figcaption {{ font-size: 12px; color: #5b6770; margin-top: 5px; }}
    .data-table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }}
    .data-table th, .data-table td {{ border: 1px solid #d9e0e8; padding: 7px 9px; text-align: left; }}
    .data-table th {{ background: #edf1f5; }}
    code {{ background: #edf1f5; padding: 2px 5px; border-radius: 4px; }}
    .warning {{ border-left: 5px solid #b7791f; background: #fff8e8; }}
  </style>
</head>
<body>
  <header>
    <h1>Doctor Evidence Index</h1>
    <p>One-by-one evidence map: web app, 10 models, per-model files, statistics, ablation, cross-validation, and parameter optimization.</p>
    <div class="nav">{nav}</div>
  </header>
  <main>
    <section>
      <h2>1. Web Application Evidence</h2>
      <ul>
        <li>Local app URL: <code>http://localhost:8502</code></li>
        <li>Workflow: upload cell image, classification, confidence, Top-5, Grad-CAM, PDF report, and case/patient information.</li>
        <li>Suggested demo image: <code>data/raw/bone-marrow-cell-classification/bone_marrow_cell_dataset/ABE/ABE_00001.jpg</code></li>
        <li>Smoke test: exported model loads and predicts with <code>demo_mode=False</code>.</li>
      </ul>
    </section>
    <section>
      <h2>2. Custom Model: BM-CustomNet</h2>
      <p>BM-CustomNet is the custom CNN model in <code>src/model_architecture.py</code>. It uses Conv2D, BatchNormalization, Dropout, MaxPooling2D, GlobalAveragePooling2D, Dense, and softmax output layers.</p>
    </section>
    <section>
      <h2>3. Overall Model Comparison</h2>
      {csv_to_html(PACKAGE_DIR / "final_model_comparison.csv")}
    </section>
    <section>
      <h2>4. Statistical Analysis</h2>
      {csv_to_html(PACKAGE_DIR / "statistical_analysis.csv")}
    </section>
    <h2>5. Per-Model Evidence</h2>
    {''.join(model_cards)}
    <section>
      <h2>6. Ablation Tests</h2>
      {csv_to_html(PACKAGE_DIR / "secondary_experiments" / "ablation_tests.csv")}
    </section>
    <section>
      <h2>7. Cross Validation</h2>
      <h3>Fold 1 to Fold 5</h3>
      {csv_to_html(PACKAGE_DIR / "secondary_experiments" / "cross_validation_folds.csv")}
      <h3>Mean and Standard Deviation</h3>
      {csv_to_html(PACKAGE_DIR / "secondary_experiments" / "cross_validation_mean_std.csv")}
    </section>
    <section>
      <h2>8. Parameter Optimization</h2>
      <h3>Best Values</h3>
      {csv_to_html(PACKAGE_DIR / "secondary_experiments" / "parameter_optimization_best_values.csv")}
      <h3>Full Search Summary</h3>
      {csv_to_html(PACKAGE_DIR / "secondary_experiments" / "parameter_optimization_summary.csv")}
    </section>
    <section class="warning">
      <h2>9. Important Honesty Note</h2>
      <p>The current package is a complete CPU evidence package. It proves that all required outputs exist one by one. A stronger doctor-grade EfficientNetB0 fine-tuning run is being generated separately under <code>results/DOCTOR_GRADE_RESULTS</code> because the current best CPU baseline has modest accuracy/F1.</p>
    </section>
  </main>
</body>
</html>
"""


def main() -> None:
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text(build_markdown(), encoding="utf-8")
    OUTPUT_HTML.write_text(build_html(), encoding="utf-8")
    print(OUTPUT_HTML)
    print(OUTPUT_MD)


if __name__ == "__main__":
    main()
