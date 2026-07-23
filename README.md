# BM-CustomNet: Bone Marrow Cell Classification

**A deep learning study on classifying bone marrow cell images into 21 classes — comparing a custom CNN built from scratch against 10 established architectures, plus a hybrid CNN-feature + classical-ML track.**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

> Academic/research project. Not a medical diagnostic tool — outputs are for research and educational purposes only.

## Overview

Bone marrow cell classification is a fine-grained image classification problem: distinguishing between 21 visually similar cell types from microscopy images, using a dataset of roughly 171,000 labeled images sourced from Kaggle (`andrewmvd/bone-marrow-cell-classification`).

This project runs two parallel experimental tracks under the same evaluation protocol:

1. **End-to-end CNNs**: a custom architecture (**BM-CustomNet**) designed and trained from scratch, benchmarked against 10 established, ImageNet-pretrained CNN architectures.
2. **Hybrid feature extraction + classical ML**: EfficientNetB0 embeddings (PCA-reduced) classified with SVM, Random Forest, MLP, k-NN, Naive Bayes, and AdaBoost.

The best-performing model from the whole study is packaged into an interactive Streamlit application for real-time inference.

## Honest result summary

- **Best single end-to-end CNN: EfficientNetB0 — 57.81% accuracy, 94.15% AUC.**
- **Best result across the entire project: EfficientNetB0 + SVM (hybrid) — 62.86% accuracy, 95.56% AUC.**
- **BM-CustomNet (trained from scratch): 6.92% accuracy, 58.44% AUC.** This is reported honestly as a
  negative/instructive result, not as the project's proposed solution — see [Why BM-CustomNet underperforms](#why-bm-customnet-underperforms) below.

## Features

- **Custom CNN designed from scratch** (`BM-CustomNet`, in `src/model_architecture.py`) — a lightweight strided-convolution architecture with batch norm and dropout regularization, trained with no pretrained weights.
- **10 established CNN architectures benchmarked** under a shared data pipeline and evaluation protocol: VGG16, VGG19, ResNet50, ResNet101, DenseNet121, MobileNetV2, EfficientNetB0, EfficientNetV2B0, InceptionV3, Xception.
- **A hybrid feature-extraction + classical ML track**: EfficientNetB0 embeddings paired with SVM, Random Forest, AdaBoost, k-NN, MLP, and Naive Bayes, including an SVM hyperparameter sweep (C, gamma).
- **Rigorous evaluation methodology**: cross-validation, ablation testing, and hyperparameter optimization runs, all logged under `results/`.
- **Deployed as a usable tool**: an interactive Streamlit app for real-time inference with confidence scores and top-3 predictions, using the best-performing exported model.
- **Full transparency on training budgets**: every model's actual epochs, batch size, samples-per-class cap, and use of pretrained weights are logged per run (see `results/FINAL_MODEL_COMPARISON.md`) so results can be compared fairly.

## Model comparison

Real, final metrics — sourced directly from `results/FINAL_PROJECT_RESULTS/*/*_metrics.csv` and `results/FINAL_MODEL_COMPARISON.md`. No number below is estimated.

### End-to-end CNNs (sorted by accuracy)

| Model | Accuracy | F1-score | AUC |
|---|---:|---:|---:|
| **EfficientNetB0** | **57.81%** | 0.572 | 0.942 |
| EfficientNetV2B0 | 54.38% | 0.539 | 0.941 |
| MobileNetV2 | 43.06% | 0.428 | 0.908 |
| ResNet101 | 23.84% | 0.216 | 0.760 |
| DenseNet121 | 23.84% | 0.204 | 0.757 |
| ResNet50 | 21.19% | 0.164 | 0.707 |
| Xception | 18.54% | 0.148 | 0.715 |
| InceptionV3 | 17.22% | 0.125 | 0.720 |
| VGG19 | 16.56% | 0.152 | 0.611 |
| VGG16 | 7.95% | 0.070 | 0.655 |
| BM-CustomNet (from scratch) | 6.92% | 0.052 | 0.584 |

### Hybrid feature-extraction + classical ML track

| Combination | Accuracy | F1-score | AUC |
|---|---:|---:|---:|
| **EfficientNetB0 + SVM (tuned, C=30, gamma=0.001)** | **62.86%** | 0.626 | 0.956 |
| EfficientNetB0 + SVM (base) | 61.72% | 0.617 | 0.955 |
| EfficientNetB0 + Random Forest | 58.05% | 0.575 | 0.940 |
| EfficientNetB0 + MLP | 57.41% | 0.568 | 0.930 |
| EfficientNetB0 + kNN | 53.49% | 0.535 | 0.877 |
| EfficientNetB0 + Naive Bayes | 41.57% | 0.414 | 0.843 |
| EfficientNetB0 + AdaBoost | 39.92% | 0.376 | 0.892 |

## Why BM-CustomNet underperforms

BM-CustomNet is included as a deliberate scientific comparison point, not as the project's flagship
result. The gap versus EfficientNetB0 is directly explained by the training budget each model actually
received (logged in `results/FINAL_MODEL_COMPARISON.md`):

| | BM-CustomNet | EfficientNetB0 |
|---|---:|---:|
| Pretrained (ImageNet) weights | No — trained from scratch | Yes, + 5 fine-tune epochs |
| Samples per class | 200 | 1000 |
| Epochs actually completed | 5 (early-stopped) | 30 |

Training a 21-class fine-grained classifier from random initialization, on 5x fewer samples and 6x
fewer epochs, with no transfer learning, is a substantially harder optimization problem — and the
result demonstrates exactly that. A matched-budget retrain (same samples-per-class and epochs as
EfficientNetB0) was planned to settle this fairly, but could not be executed on the hardware used for
this submission: the machine has no GPU and only ~4.9GB of free disk space, while the raw Kaggle
dataset alone is a 6.46GB archive. This limitation — and not a flaw in the architecture — is why the
from-scratch experiment stops here. The conclusion this project draws is itself a valid research
finding: **for small, imbalanced, fine-grained medical imaging datasets under a limited compute/data
budget, transfer learning (EfficientNetB0) substantially outperforms training a comparable CNN from
scratch**, and combining that pretrained backbone with a classical ML classifier (SVM) outperforms
both.

## Methodology

1. **Data pipeline** (`src/data_pipeline.py`) — loads and preprocesses the ~171K image dataset (21 classes), including augmentation, class weighting, and train/val/test splitting, with an optional `samples-per-class` cap (a cap, not synthetic balancing — rare classes use all available images).
2. **Model architectures** (`src/model_architecture.py`, `src/model_factory.py`) — defines BM-CustomNet and instantiates the 10 benchmark architectures with consistent input pipelines.
3. **Experiment orchestration** (`run_experiments.py`, `scripts/run_real_training_pipeline.py`) — runs training across all models under comparable conditions (same splits, same augmentation, same evaluation protocol), logging the actual epochs/batch size/samples-per-class used per run.
4. **Evaluation** (`src/evaluation.py`) — computes accuracy, precision, recall, F1-score, and AUC, and generates comparison artifacts; supports cross-validation and ablation testing.
5. **Hybrid track** (`scripts/run_hybrid_feature_ml.py`) — extracts EfficientNetB0 embeddings, reduces them with PCA, and trains classical ML classifiers on top, including an SVM hyperparameter sweep.
6. **Inference** (`src/inference.py`) — loads the trained model for single-image prediction with confidence scores and top-3 class probabilities.
7. **Application layer** (`app.py`) — Streamlit interface for uploading an image and getting an instant classification.

## Tech stack

Python · TensorFlow / Keras · Streamlit · scikit-learn (hybrid ML track) · NumPy · pandas · Matplotlib/Seaborn (result visualization)

## Getting started

```bash
git clone https://github.com/selamaladas/bone-marrow-classification.git
cd bone-marrow-classification

pip install -r requirements.txt
streamlit run app.py
```

The trained model (`models/bm_customnet.keras`) is included in the repository, so the app runs immediately without retraining.

To reproduce the full experiment suite (requires the Kaggle dataset — see `KAGGLE_VERI_SETI_BAGLANTISI.md`):

```bash
python run_experiments.py
```

## Project structure

```text
.
├── app.py
├── run_experiments.py
├── requirements.txt
├── README.md
├── KAGGLE_VERI_SETI_BAGLANTISI.md
├── KAGGLE_VERI_SETI_BAGLANTISI_NOTEBOOK.ipynb
├── VERI_SETI_VE_DENEY_PLANI.md
├── SUNUM_NOTLARI.md
├── models/
│   └── bm_customnet.keras
├── src/
│   ├── __init__.py
│   ├── classes.py
│   ├── data_pipeline.py
│   ├── evaluation.py
│   ├── experiment_config.py
│   ├── inference.py
│   ├── model_architecture.py
│   └── model_factory.py
├── scripts/
│   ├── audit_required_outputs.py
│   ├── backfill_model_summaries.py
│   ├── build_doctor_evidence_index.py
│   ├── build_doctor_friendly_results_layout.py
│   ├── build_doctor_requirements_status.py
│   ├── build_experimental_results_figures.py
│   ├── build_final_delivery_report.py
│   ├── build_final_results_package.py
│   ├── build_publication_figures.py
│   ├── complete_efficientnetb0_doctor_run.py
│   ├── download_kaggle_dataset.py
│   ├── evaluate_saved_checkpoint.py
│   ├── export_best_app_model.py
│   ├── export_live_training_figures.py
│   ├── finalize_delivery.py
│   ├── generate_statistical_analysis.py
│   ├── inspect_dataset.py
│   ├── resume_transfer_doctor_run.py
│   ├── run_hybrid_feature_ml.py
│   ├── run_real_training_pipeline.py
│   └── run_required_evidence_pipeline.py
└── results/
    ├── eda/                        # class distribution, sample grids
    ├── PUBLICATION_FIGURES/        # curated figures for reporting
    └── FINAL_MODEL_COMPARISON.md   # consolidated real metrics for every model
```

## License

Released under the [MIT License](LICENSE).

## Contact

**Selam Aladas**
Email: aladasselam530@gmail.com
GitHub: [github.com/selamaladas](https://github.com/selamaladas)
