# Kaggle Veri Seti Bağlantısı ve Projede Kullanımı

> Notebook formatinda canli gosterim icin `KAGGLE_VERI_SETI_BAGLANTISI_NOTEBOOK.ipynb` dosyasi hazirlanmistir.

## 1. Kullanılan Veri Seti

Bu projede kemik iliği hücrelerini sınıflandırmak için Kaggle üzerinde yayınlanan **Bone Marrow Cell Classification** veri seti kullanılmıştır.

Veri seti:

```text
andrewmvd/bone-marrow-cell-classification
```

Proje içinde bu veri seti şu klasöre bağlanmıştır:

```text
data/raw/bone-marrow-cell-classification
```

Bu klasörün içinde her hücre sınıfı ayrı bir klasör olarak tutulur. Örneğin:

```text
data/raw/bone-marrow-cell-classification/NGB/
data/raw/bone-marrow-cell-classification/BLA/
data/raw/bone-marrow-cell-classification/PEB/
```

Buradaki klasör adı, görüntünün sınıf etiketi olarak kullanılır.

## 2. Kaggle'dan Veri Setini İndirme

Veri setini indirmek için proje içinde şu script hazırlanmıştır:

```text
scripts/download_kaggle_dataset.py
```

Bu script, Kaggle API üzerinden veri setini indirir, ZIP dosyasını açar ve dosyaları proje içindeki `data/raw/bone-marrow-cell-classification` klasörüne yerleştirir.

Varsayılan hedef klasör script içinde şu şekilde tanımlanmıştır:

```python
DEFAULT_OUTPUT_DIR = Path("data/raw/bone-marrow-cell-classification")
```

Kaggle veri seti adı ise `src/classes.py` dosyasında tutulur:

```python
KAGGLE_DATASET_SLUG = "andrewmvd/bone-marrow-cell-classification"
```

Çalıştırma komutu:

```bash
python scripts/download_kaggle_dataset.py
```

Bu adımdan sonra veri seti proje içine fiziksel olarak indirilmiş olur.

## 3. Beklenen Klasör Yapısı

Veri seti indirildikten sonra klasör yapısı şu şekildedir:

```text
data/raw/bone-marrow-cell-classification/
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

Her klasör bir hücre sınıfını temsil eder. Örneğin:

```text
NGB klasörü -> Band neutrophil sınıfı
BLA klasörü -> Blast sınıfı
PEB klasörü -> Proerythroblast sınıfı
```

## 4. Sınıf İsimleri Nerede Tanımlandı?

Projede kullanılan 21 sınıf `src/classes.py` dosyasında tanımlanmıştır:

```python
CLASS_NAMES = [
    "ABE",
    "ART",
    "BAS",
    "BLA",
    "EBO",
    "EOS",
    "FGC",
    "HAC",
    "KSC",
    "LYI",
    "LYT",
    "MMZ",
    "MON",
    "MYB",
    "NGB",
    "NGS",
    "NIF",
    "OTH",
    "PEB",
    "PLM",
    "PMO",
]
```

Bu liste, klasör adları ile model etiketleri arasında bağlantı kurmak için kullanılır.

## 5. Veri Seti Koda Nasıl Bağlandı?

Asıl bağlantı `src/data_pipeline.py` dosyasında yapılmıştır.

Önce sınıf isimleri sayısal index değerlerine dönüştürülür:

```python
class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}
```

Örnek olarak:

```text
ABE -> 0
ART -> 1
BAS -> 2
...
NGB -> 14
...
PMO -> 20
```

Daha sonra proje, veri seti klasörünün içinde bütün görüntüleri tarar:

```python
for file_path in data_path.rglob("*"):
```

Her görüntü için dosya yolundaki klasör isimlerine bakılır. Eğer dosya yolunda `CLASS_NAMES` içinde bulunan bir sınıf adı varsa, o görüntünün etiketi bu sınıf olarak kabul edilir:

```python
label_name = next(
    (part for part in file_path.parts if part in class_to_index),
    None,
)
```

Son olarak görüntü yolu ve etiketi listeye eklenir:

```python
paths.append(str(file_path))
labels.append(class_to_index[label_name])
```

Yani örnek olarak şu dosya:

```text
data/raw/bone-marrow-cell-classification/NGB/NGB_00001.jpg
```

şu şekilde yorumlanır:

```text
Görüntü yolu: data/raw/.../NGB/NGB_00001.jpg
Klasör adı: NGB
Etiket: NGB
Sayısal label: CLASS_NAMES içindeki NGB index değeri
```

Bu nedenle label dosyasını elle yazmaya gerek kalmaz. Klasör adı doğrudan etiket olarak kullanılır.

## 6. Eğitim Scripti Veri Setini Nasıl Kullanıyor?

Eğitim işlemi `run_experiments.py` dosyası üzerinden yapılır.

Varsayılan veri seti yolu burada tanımlıdır:

```python
DEFAULT_DATA_DIR = "data/raw/bone-marrow-cell-classification"
```

Eğitim komutu çalıştırılırken veri yolu `--data-dir` parametresi ile verilir:

```bash
python run_experiments.py train-all --data-dir data/raw/bone-marrow-cell-classification
```

`run_experiments.py` içinde bu veri yolu `discover_images()` fonksiyonuna gönderilir:

```python
paths, labels = discover_images(args.data_dir)
```

Bu satırdan sonra elimizde iki temel bilgi olur:

```text
paths  -> tüm görüntü dosyalarının yolları
labels -> bu görüntülerin sayısal sınıf etiketleri
```

Daha sonra veri seti eğitim, doğrulama ve test parçalarına ayrılır:

```python
splits = split_dataset(paths, labels, seed=args.seed)
```

Projede kullanılan oran:

```text
Train: 70%
Validation: 15%
Test: 15%
```

## 7. Görüntüler Modele Girmeden Önce Nasıl Hazırlandı?

Görüntü hazırlama işlemi yine `src/data_pipeline.py` içinde yapılır.

Ön işleme adımları:

```python
image = tf.io.read_file(path)
image = tf.image.decode_image(image, channels=3, expand_animations=False)
image = tf.image.resize(image, IMAGE_SIZE)
image = tf.cast(image, tf.float32) / 255.0
label = tf.one_hot(label, depth=len(CLASS_NAMES))
```

Bu adımların anlamı:

```text
1. Görüntü dosyası okunur.
2. Görüntü RGB formatında açılır.
3. Görüntü 224x224 piksele getirilir.
4. Piksel değerleri 0-255 aralığından 0-1 aralığına dönüştürülür.
5. Sınıf etiketi one-hot formatına çevrilir.
```

Bu sayede tüm görüntüler modele aynı formatta girer.

## 8. Data Augmentation

Modelin ezber yapmasını azaltmak için eğitim sırasında data augmentation uygulanır.

Kullanılan işlemler:

```python
image = tf.image.rot90(image, k=rotations)
image = tf.image.random_flip_left_right(image)
image = tf.image.random_flip_up_down(image)
image = tf.image.random_brightness(image, max_delta=0.08)
image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
```

Bu işlemler sayesinde model aynı hücreyi farklı açılardan, farklı parlaklık ve kontrast değerlerinde görmüş gibi öğrenir.

## 9. TensorFlow Dataset Oluşturma

Son aşamada görüntü yolları ve etiketler TensorFlow dataset yapısına çevrilir:

```python
dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
```

Eğitim için shuffle, preprocessing, augmentation, batch ve prefetch uygulanır:

```python
dataset = dataset.shuffle(...)
dataset = dataset.map(_load_image, ...)
dataset = dataset.map(_augment_image, ...)
return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
```

Bu yapı sayesinde model veriyi verimli şekilde okuyup eğitebilir.

## 10. Hocaya Anlatılacak Kısa Metin

Bu projede Kaggle üzerindeki Bone Marrow Cell Classification veri setini kullandım. Veri setini `scripts/download_kaggle_dataset.py` scripti ile indirilebilir hale getirdim ve proje içinde `data/raw/bone-marrow-cell-classification` klasörüne bağladım.

Veri setindeki her hücre sınıfı ayrı bir klasör olarak tutuluyor. Örneğin `NGB` klasöründeki görüntüler `NGB` etiketiyle, `BLA` klasöründeki görüntüler `BLA` etiketiyle okunuyor.

Kod tarafında sınıflar `src/classes.py` dosyasında tanımlı. `src/data_pipeline.py` içindeki `discover_images()` fonksiyonu bütün görüntüleri tarıyor ve dosya yolundaki klasör adına bakarak etiketi otomatik çıkarıyor. Böylece ekstra bir label dosyası yazmaya gerek kalmadan klasör yapısından etiketleme yapılmış oluyor.

Daha sonra görüntüler 224x224 boyutuna getiriliyor, normalize ediliyor ve TensorFlow dataset formatına dönüştürülüyor. Eğitim scripti olan `run_experiments.py`, bu veri yolunu `--data-dir` parametresi ile alıyor ve modeli bu veri üzerinden eğitiyor.

## 11. Hocaya Gösterilecek Kod Sırası

Sunumda şu sırayla göstermek en anlaşılır akış olur:

1. Veri seti klasörü:

```text
data/raw/bone-marrow-cell-classification
```

2. Sınıf listesi:

```text
src/classes.py
```

3. Veri seti okuma ve label çıkarma:

```text
src/data_pipeline.py
```

Özellikle:

```python
class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}
```

ve:

```python
label_name = next(
    (part for part in file_path.parts if part in class_to_index),
    None,
)
```

4. Eğitim dosyası:

```text
run_experiments.py
```

Özellikle:

```python
paths, labels = discover_images(args.data_dir)
```

5. Eğitim komutu:

```bash
python run_experiments.py train-all --data-dir data/raw/bone-marrow-cell-classification
```

## 12. Hocaya Canlı Olarak Nasıl Gösterilir?

Hocaya veri setinin nasıl indirildiğini ve projeye nasıl bağlandığını göstermek için şu akış izlenebilir.

### 12.1 Kaggle API Token

Önce Kaggle hesabından API token alınır. Kaggle hesabında:

```text
Account -> Create New Token
```

Bu işlem `kaggle.json` dosyasını indirir.

Windows'ta bu dosyanın olması gereken klasör:

```text
C:\Users\<kullanici_adi>\.kaggle\kaggle.json
```

Önemli: `kaggle.json` dosyası kişisel API anahtarı içerir. Hocaya dosyanın içeriği gösterilmemelidir. Sadece dosyanın doğru klasörde bulunduğu söylenmelidir.

### 12.2 Projedeki Kaggle Dataset Bilgisi

Veri seti adı kodda `src/classes.py` içinde tanımlıdır:

```python
KAGGLE_DATASET_SLUG = "andrewmvd/bone-marrow-cell-classification"
```

Bu satır şunu gösterir:

```text
Projede kullanılacak Kaggle veri seti:
andrewmvd/bone-marrow-cell-classification
```

### 12.3 İndirme Scripti

Veri setini indiren dosya:

```text
scripts/download_kaggle_dataset.py
```

Bu dosyada varsayılan hedef klasör:

```python
DEFAULT_OUTPUT_DIR = Path("data/raw/bone-marrow-cell-classification")
```

Yani veri seti indirildikten sonra proje içinde şu klasöre yerleşir:

```text
data/raw/bone-marrow-cell-classification
```

### 12.4 İndirme Komutu

Hocaya gösterilecek indirme komutu:

```bash
python scripts/download_kaggle_dataset.py
```

Eğer sanal ortam kullanılıyorsa:

```bash
.venv\Scripts\python.exe scripts\download_kaggle_dataset.py
```

Bu script şunları yapar:

```text
1. Kaggle API bilgilerini kontrol eder.
2. Kaggle veri setini indirir.
3. ZIP dosyasını açar.
4. 21 sınıf klasörünün oluştuğunu kontrol eder.
5. Veri setini data/raw/bone-marrow-cell-classification altına hazırlar.
```

### 12.5 Veri Setinin İndiğini Kanıtlama

İndirme sonrası şu klasör açılır:

```text
data/raw/bone-marrow-cell-classification
```

Burada 21 sınıf klasörü görünmelidir:

```text
ABE, ART, BAS, BLA, EBO, EOS, FGC, HAC, KSC, LYI, LYT,
MMZ, MON, MYB, NGB, NGS, NIF, OTH, PEB, PLM, PMO
```

Bu noktada hocaya şu açıklama yapılabilir:

> Veri seti Kaggle'dan indirildi ve proje içine sınıf klasörleriyle birlikte yerleştirildi. Her klasör bir hücre sınıfını temsil ediyor.

### 12.6 Veri Setinin Koda Bağlandığını Gösterme

Asıl bağlantı `src/data_pipeline.py` dosyasındadır.

Hocaya özellikle şu satırlar gösterilebilir:

```python
class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}
```

Bu satır sınıf isimlerini sayısal label değerlerine çevirir.

Sonra:

```python
for file_path in data_path.rglob("*"):
```

Bu satır veri seti klasöründeki tüm görüntüleri tarar.

En önemli bağlantı satırı:

```python
label_name = next(
    (part for part in file_path.parts if part in class_to_index),
    None,
)
```

Bu satır görüntünün dosya yolundaki klasör adını bulur. Eğer klasör adı `NGB` ise görüntünün etiketi `NGB` olur. Eğer klasör adı `BLA` ise etiketi `BLA` olur.

Sonra görüntü yolu ve label kaydedilir:

```python
paths.append(str(file_path))
labels.append(class_to_index[label_name])
```

### 12.7 Eğitim Dosyasında Veri Yolu

Eğitim scripti `run_experiments.py` içinde veri seti şu parametreyle alınır:

```python
parser.add_argument("--data-dir", required=True, help="Sinif klasorlerini iceren veri seti yolu")
```

Eğitim sırasında bu yol `discover_images()` fonksiyonuna gönderilir:

```python
paths, labels = discover_images(args.data_dir)
```

Bu satırdan sonra eğitim için tüm görüntü yolları ve etiketleri hazır hale gelir.

### 12.8 Hocaya Söylenecek Kısa Cümle

> Kaggle veri setini `scripts/download_kaggle_dataset.py` ile indirdim. Veri seti `data/raw/bone-marrow-cell-classification` klasörüne yerleşiyor. Her hücre sınıfı ayrı klasörde duruyor. `src/data_pipeline.py` dosyasındaki `discover_images()` fonksiyonu bu klasörleri tarıyor ve klasör adını otomatik label olarak alıyor. Böylece Kaggle'dan gelen veri seti eğitim koduna bağlanmış oluyor.

### 12.9 Canlı Gösterim Sırası

Hocaya pratik gösterim için şu sıra kullanılabilir:

```text
1. scripts/download_kaggle_dataset.py dosyasını aç.
2. DEFAULT_OUTPUT_DIR satırını göster.
3. src/classes.py dosyasını aç.
4. KAGGLE_DATASET_SLUG ve CLASS_NAMES listesini göster.
5. data/raw/bone-marrow-cell-classification klasörünü aç.
6. 21 sınıf klasörünü göster.
7. src/data_pipeline.py dosyasını aç.
8. discover_images() fonksiyonunda klasör adından label çıkarıldığını göster.
9. run_experiments.py dosyasında --data-dir ve discover_images(args.data_dir) satırlarını göster.
```
