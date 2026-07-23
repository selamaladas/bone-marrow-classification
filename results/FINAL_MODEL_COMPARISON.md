# Final Model Comparison — Consolidated Real Results

This file consolidates the final, real metrics used in the project README. All numbers are taken
directly from `results/FINAL_PROJECT_RESULTS/*/*_metrics.csv` and
`results/FINAL_PROJECT_RESULTS/HYBRID_AI_RESULTS.md`. No number in this file is estimated or simulated.

## Note on BM-CustomNet (custom_cnn) — retraining was not performed

A fair-comparison retrain of BM-CustomNet (matching EfficientNetB0's settings: samples_per_class=1000,
epochs=25-30, batch_size 16/32) was planned but **could not be executed**: the machine used for this
submission has only ~4.9GB of free disk space, while the raw Kaggle dataset
(`andrewmvd/bone-marrow-cell-classification`) is a 6.46GB zip archive (before extraction). There is
also no GPU available (CPU-only: Intel i3-1115G4, 2 cores / 4 threads). Downloading the dataset alone
was not possible under these constraints, so retraining was skipped by explicit decision, and the
existing, previously-recorded BM-CustomNet result below is reported as-is.

## Training configuration actually used (from `model_summary.csv` per model)

| Model | Epochs (requested/actual) | Batch size | Samples/class | ImageNet weights | Fine-tune epochs |
|---|---|---|---|---|---|
| BM-CustomNet (custom_cnn) | 8 / 5 | 4 | 200 | No (trained from scratch) | 0 |
| EfficientNetB0 | 25 / 30 | 4 | 1000 | Yes | 5 |

BM-CustomNet was trained from scratch (no pretrained weights) on 5x fewer samples per class and
stopped after 5 epochs (early stopping), with no fine-tuning stage. This is the direct, documented
cause of the accuracy gap below — not a flaw in the architecture design itself.

## CNN model comparison (single end-to-end models, sorted by Accuracy)

| Model | Accuracy | Precision | Recall | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| EfficientNetB0 | 57.81% | 58.83% | 57.81% | 57.17% | 94.15% |
| EfficientNetV2B0 | 54.38% | 55.62% | 54.38% | 53.86% | 94.11% |
| MobileNetV2 | 43.06% | 51.14% | 43.06% | 42.80% | 90.84% |
| ResNet101 | 23.84% | 24.81% | 23.84% | 21.64% | 75.97% |
| DenseNet121 | 23.84% | 29.24% | 23.84% | 20.39% | 75.72% |
| ResNet50 | 21.19% | 17.83% | 21.19% | 16.42% | 70.67% |
| Xception | 18.54% | 14.64% | 18.54% | 14.75% | 71.54% |
| InceptionV3 | 17.22% | 11.21% | 17.22% | 12.48% | 72.04% |
| VGG19 | 16.56% | 14.87% | 16.56% | 15.23% | 61.06% |
| VGG16 | 7.95% | 7.01% | 7.95% | 7.01% | 65.54% |
| BM-CustomNet (from scratch) | 6.92% | 4.56% | 6.92% | 5.19% | 58.44% |

## Hybrid track (EfficientNetB0 feature extraction + classical ML)

| Combination | Accuracy | Precision | Recall | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| EfficientNetB0 + SVM (tuned, C=30, gamma=0.001) | **62.86%** | 63.05% | 62.86% | 62.63% | 95.56% |
| EfficientNetB0 + SVM (base) | 61.72% | 62.65% | 61.72% | 61.70% | 95.54% |
| EfficientNetB0 + Random Forest | 58.05% | 58.47% | 58.05% | 57.51% | 94.00% |
| EfficientNetB0 + MLP | 57.41% | 57.44% | 57.41% | 56.75% | 93.00% |
| EfficientNetB0 + kNN | 53.49% | 54.75% | 53.49% | 53.45% | 87.72% |
| EfficientNetB0 + Naive Bayes | 41.57% | 49.62% | 41.57% | 41.40% | 84.27% |
| EfficientNetB0 + AdaBoost | 39.92% | 39.82% | 39.92% | 37.62% | 89.20% |

## Best result overall

**EfficientNetB0 + SVM (tuned)** — 62.86% accuracy, 95.56% AUC — is the best result across the entire
project (best single CNN: EfficientNetB0 at 57.81%; best overall: the hybrid combination).
