from pathlib import Path

import pandas as pd


METRICS = ["Precision", "Recall", "F1-score", "Accuracy", "AUC"]


def load_comparison(package_dir: Path) -> pd.DataFrame:
    path = package_dir / "final_model_comparison.csv"
    if not path.exists():
        return pd.DataFrame(columns=["Display Name", *METRICS])
    frame = pd.read_csv(path)
    for metric in METRICS:
        if metric in frame:
            frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    return frame


def build_analysis(comparison: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    if comparison.empty:
        empty = pd.DataFrame(
            [{"Item": "Status", "Value": "No completed model comparison file was found."}]
        )
        return empty, "# Statistical Analysis\n\nNo completed model comparison file was found.\n"

    best = comparison.sort_values("F1-score", ascending=False).iloc[0]
    weakest = comparison.sort_values("F1-score", ascending=True).iloc[0]
    means = comparison[METRICS].mean(numeric_only=True)
    stds = comparison[METRICS].std(numeric_only=True)

    rows = [
        {"Item": "Best Model", "Value": best["Display Name"], "Basis": "Highest F1-score"},
        {"Item": "Weakest Model", "Value": weakest["Display Name"], "Basis": "Lowest F1-score"},
        {"Item": "Mean Precision", "Value": means.get("Precision"), "Basis": "Completed models"},
        {"Item": "Mean Recall", "Value": means.get("Recall"), "Basis": "Completed models"},
        {"Item": "Mean F1-score", "Value": means.get("F1-score"), "Basis": "Completed models"},
        {"Item": "Mean Accuracy", "Value": means.get("Accuracy"), "Basis": "Completed models"},
        {"Item": "Mean AUC", "Value": means.get("AUC"), "Basis": "Completed models"},
        {"Item": "Std Precision", "Value": stds.get("Precision"), "Basis": "Completed models"},
        {"Item": "Std Recall", "Value": stds.get("Recall"), "Basis": "Completed models"},
        {"Item": "Std F1-score", "Value": stds.get("F1-score"), "Basis": "Completed models"},
        {"Item": "Std Accuracy", "Value": stds.get("Accuracy"), "Basis": "Completed models"},
        {"Item": "Std AUC", "Value": stds.get("AUC"), "Basis": "Completed models"},
    ]
    analysis = pd.DataFrame(rows)

    markdown = [
        "# Statistical Analysis",
        "",
        f"Best model: {best['Display Name']} based on the highest F1-score ({best['F1-score']:.4f}).",
        f"Weakest model: {weakest['Display Name']} based on the lowest F1-score ({weakest['F1-score']:.4f}).",
        "",
        "## Mean Performance",
        "",
        "| Metric | Mean | Std |",
        "| --- | ---: | ---: |",
    ]
    for metric in METRICS:
        markdown.append(f"| {metric} | {means.get(metric):.4f} | {stds.get(metric):.4f} |")

    markdown.extend(
        [
            "",
            "## Interpretation",
            "",
            "The best-performing model is the one with the strongest balance between precision and recall, measured by F1-score. "
            "A higher AUC indicates better class separability across one-vs-rest ROC curves. "
            "The final interpretation should be updated after all ten models are completed, because the current analysis only uses completed model folders.",
            "",
        ]
    )
    return analysis, "\n".join(markdown)


def main() -> None:
    package_dir = Path("results") / "FINAL_PROJECT_RESULTS"
    package_dir.mkdir(parents=True, exist_ok=True)
    comparison = load_comparison(package_dir)
    analysis, markdown = build_analysis(comparison)
    analysis.to_csv(package_dir / "statistical_analysis.csv", index=False)
    (package_dir / "statistical_analysis.md").write_text(markdown, encoding="utf-8")
    print(package_dir / "statistical_analysis.csv")
    print(analysis.to_string(index=False))


if __name__ == "__main__":
    main()
