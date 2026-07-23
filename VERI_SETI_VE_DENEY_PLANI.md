# Veri Seti ve Deney Planı

## Gerçek Veri Seti

Bu proje için kullanılabilecek gerçek veri seti:

- Adı: Bone Marrow Cell Classification
- Kaynak: Kaggle
- Bağlantı: https://www.kaggle.com/datasets/andrewmvd/bone-marrow-cell-classification
- İçerik: 171.374 uzman etiketli kemik iliği hücre görüntüsü
- Sınıf sayısı: 21
- Görüntü tipi: RGB, JPG
- Yaklaşık görüntü boyutu: 250x250 piksel
- Klinik bağlam: hematolojik hastalıklar, lösemi ve lenfoma örnekleri
- Lisans: CC BY 4.0

Alternatif olarak aynı veri setinin Hugging Face üzerinde parquet formatında hazırlanmış sürümleri de bulunabilir.

Veri seti akademik kaynak olarak şu çalışmalara dayandırılmalıdır:

- Matek, C., Krappe, S., Münzenmayer, C., Haferlach, T., & Marr, C. (2021). An Expert-Annotated Dataset of Bone Marrow Cytology in Hematologic Malignancies. The Cancer Imaging Archive. https://doi.org/10.7937/TCIA.AXH3-T579
- Matek, C., Krappe, S., Münzenmayer, C., Haferlach, T., & Marr, C. (2021). Highly accurate differentiation of bone marrow cell morphologies using deep neural networks on a large image dataset. Blood. https://doi.org/10.1182/blood.2020010568

## Beklenen Klasör Yapısı

Veri seti indirildikten sonra proje içinde şu yapıda tutulmalıdır:

```text
data/
└── raw/
    └── bone-marrow-cell-classification/
        ├── ABE/
        ├── ART/
        ├── BAS/
        ├── BLA/
        ├── EBO/
        ├── EOS/
        ├── FGC/
        ├── HAC/
        ├── KSC/
        ├── LYI/
        ├── LYT/
        ├── MMZ/
        ├── MON/
        ├── MYB/
        ├── NGB/
        ├── NGS/
        ├── NIF/
        ├── OTH/
        ├── PEB/
        ├── PLM/
        └── PMO/
```

## Kurulum

```bash
pip install -r requirements.txt
```

## Kaggle Indirme ve EDA

Kaggle API token dosyasi `C:\Users\<kullanici_adi>\.kaggle\kaggle.json` konumuna koyulduktan sonra:

```bash
python scripts/download_kaggle_dataset.py
python scripts/inspect_dataset.py --data-dir data/raw/bone-marrow-cell-classification --output-dir results/eda --write-manifest
```

EDA sonucunda sinif dagilimi, ornek goruntu grid'i ve manifest dosyasi uretilir. Bu ciktilar tez raporunun veri seti bolumunde kullanilabilir.

## 10 Model Karşılaştırması

Aşağıdaki komut 10 modeli eğitir ve her model için metrik, accuracy/loss grafiği, confusion matrix ve ROC eğrisi üretir:

```bash
python run_experiments.py train-all --data-dir data/raw/bone-marrow-cell-classification --epochs 20 --batch-size 32 --samples-per-class 500 --fine-tune-epochs 5 --export-app-model
```

Transfer learning modellerinde ImageNet ağırlıkları varsayılan olarak kullanılır. Kapatmak gerekirse `--no-imagenet-weights` parametresi verilebilir.

Karşılaştırılan modeller:

- BM-CustomNet
- VGG16
- VGG19
- ResNet50
- ResNet101
- DenseNet121
- MobileNetV2
- EfficientNetB0
- InceptionV3
- Xception

## Main Contributions

- A deep learning based bone marrow cell classification system was developed.
- 10 different CNN and transfer learning models were compared.
- A custom CNN architecture named BM-CustomNet was proposed.
- Accuracy/loss graphs, confusion matrices and ROC curves were generated for each model.
- Statistical analysis, cross validation, hyperparameter optimization and ablation tests were performed.
- The best model was integrated into a web application for clinical decision support.

## Accuracy ve Loss Grafikleri

Her model için şu dosya oluşturulur:

```text
results/.../model_adi/model_adi_accuracy_loss.png
results/.../model_adi/model_adi_model_summary.csv
```

Bu grafiklerde training accuracy, validation accuracy, training loss ve validation loss birlikte gösterilir.

## Confusion Matrix

Her model için:

```text
results/.../model_adi/model_adi_confusion_matrix.png
results/.../model_adi/model_adi_confusion_matrix.csv
```

Bu çıktılar modelin hangi sınıflarda hata yaptığını analiz etmek için kullanılır.

## ROC Eğrileri ve AUC

Her model için:

```text
results/.../model_adi/model_adi_roc_curves.png
results/.../model_adi/model_adi_class_auc.csv
```

ROC eğrileri one-vs-rest yaklaşımı ile çizilir. Makro AUC değeri genel performans karşılaştırması için kullanılır.

## İstatistiksel Analiz

Model karşılaştırması sonucu şu dosyaya kaydedilir:

```text
results/.../model_karsilastirma_ozeti.csv
```

Bu tabloda şu metrikler bulunur:

- Accuracy
- Precision
- Recall
- F1-score
- AUC

## Cross Validation

5-Fold Cross Validation için:

```bash
python run_experiments.py cross-validation --data-dir data/raw/bone-marrow-cell-classification --epochs 20 --batch-size 32 --samples-per-class 500 --folds 5
```

Çıktılar:

```text
cross_validation_folds.csv
cross_validation_mean_std.csv
```

Bu dosyalarda her fold sonucu, mean accuracy ve standard deviation bulunur.

## Parametre Optimizasyonu

Learning rate, batch size, optimizer ve dropout değerlerini karşılaştırmak için:

```bash
python run_experiments.py optimize --data-dir data/raw/bone-marrow-cell-classification --epochs 10 --samples-per-class 300
```

Varsayılan olarak şu değerler denenir:

- Learning Rate: 0.001, 0.0001
- Batch Size: 16, 32, 64
- Optimizer: Adam, SGD
- Dropout: 0.3, 0.5
- Samples per Class: 100, 300, 500

Sonuç dosyaları:

```text
parametre_optimizasyonu_ozeti.csv
parametre_optimizasyonu_en_iyi_degerler.csv
```

## Ablasyon Testleri

BM-CustomNet bileşenlerini analiz etmek için:

```bash
python run_experiments.py ablation --data-dir data/raw/bone-marrow-cell-classification --epochs 10 --samples-per-class 300
```

Test edilen durumlar:

- Without Augmentation
- With Augmentation
- Without Dropout
- With Dropout
- Without BatchNorm
- With BatchNorm

Sonuç dosyası:

```text
ablasyon_testleri_ozeti.csv
```

## Tam Deney Akışı

Tüm deneyleri arka arkaya çalıştırmak için:

```bash
python run_experiments.py full --data-dir data/raw/bone-marrow-cell-classification --epochs 20 --batch-size 32 --samples-per-class 500 --export-app-model
```

Bu komut uzun sürebilir. GPU yoksa önce küçük bir alt küme ile deneme yapılması önerilir.

## Web Uygulamasında Gerçek Model Kullanımı

`train-all` komutunda `--export-app-model` secenegi kullanildiginda, deney sonunda en yuksek `Accuracy` degerini alan model otomatik olarak su konuma kopyalanir:

```text
models/bm_customnet.keras
```

Farkli bir secim metrigi kullanmak isterseniz `--export-metric` parametresi kullanilabilir:

```bash
python run_experiments.py train-all --data-dir data/raw/bone-marrow-cell-classification --models mobilenetv2 efficientnetb0 densenet121 --epochs 20 --batch-size 32 --samples-per-class 1000 --imagenet-weights --fine-tune-epochs 5 --export-app-model --export-metric Accuracy
```

Sonra web uygulamasını çalıştırın:

```bash
streamlit run app.py
```

Bu aşamadan sonra demo modu kapanır ve uygulama gerçek model tahmini yapar.
