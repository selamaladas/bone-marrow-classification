şdم# Kemik İliği Hücre Sınıflandırma Sistemi - Sunum Notları

> Ayrıntılı Arapça/Türkçe anlatım ve hocaya gösterilecek adım adım akış için `SUNUM_AR_TR_DETAYLI.md` dosyasına bakınız.
>
> Mevcut kayıtlı deneylerde en başarılı model MobileNetV2'dir: Accuracy `%58.14`, F1-score `%57.52`, Macro AUC `%94.55`. Bu model uygulamaya `models/bm_customnet.keras` üzerinden bağlanmıştır.
>
> Kaggle veri setinin projeye nasıl bağlandığını anlatan ayrı sayfa: `KAGGLE_VERI_SETI_BAGLANTISI.md`.

## 1. Projenin Amacı

Bu projenin amacı, kemik iliği hücre görüntülerini derin öğrenme yöntemleri kullanarak otomatik olarak sınıflandırabilen bir yapay zeka sistemi tasarlamaktır.

Sistem, kullanıcıdan bir hücre görüntüsü alır ve bu görüntünün 21 farklı hücre sınıfından hangisine ait olduğunu tahmin edecek şekilde planlanmıştır.

## 2. Problem Tanımı

Kemik iliği hücrelerinin mikroskobik görüntüler üzerinden manuel olarak incelenmesi zaman alıcıdır ve uzman yorumu gerektirir. Bu nedenle görüntü tabanlı otomatik sınıflandırma, uzmanlara karar destek sistemi olarak yardımcı olabilir.

Bu projede ele alınan problem bir multi-class image classification problemidir.

- Girdi: Hücre görüntüsü
- Çıktı: Tahmin edilen hücre sınıfı ve güven oranı
- Sınıf sayısı: 21

## 3. Veri Seti

Projede Kaggle uzerinden yayinlanan Bone Marrow Cell Classification veri seti kullanilmaktadir. Veri seti 171.374 uzman etiketli kemik iligi hucre goruntusunden olusur. Goruntuler RGB formatindadir ve JPG dosya tipindedir.

Eğitim aşamasında donanım kısıtları nedeniyle veri setinin dengeli bir alt kümesi kullanılabilir. Bu yaklaşım, her sınıftan benzer sayıda örnek alarak modelin sınıflar arasında daha adil öğrenmesini sağlar.

Veri seti indirme, sinif dagilimi analizi ve ornek goruntu raporlari proje icindeki scriptler ile tekrarlanabilir sekilde hazirlanmistir.

## 4. Veri Ön İşleme

Model eğitiminden önce görüntüler standart hale getirilir.

Uygulanan işlemler:

- Görüntülerin 224x224 piksel boyutuna getirilmesi
- RGB formatının korunması
- Piksel değerlerinin 0-1 aralığına normalize edilmesi
- Veri artırma tekniklerinin kullanılması

Kullanılabilecek data augmentation yöntemleri:

- Rotation
- Horizontal veya vertical flip
- Zoom
- Küçük kaydırma işlemleri

Bu işlemler modelin ezberlemesini azaltır ve daha iyi genelleme yapmasına yardımcı olur.

## 5. Kullanılan Modeller

Bu çalışma kapsamında farklı derin öğrenme modellerinin karşılaştırılması planlanmıştır:

- Custom CNN
- VGG16
- VGG19
- ResNet50
- ResNet101
- DenseNet121
- MobileNetV2
- EfficientNetB0
- InceptionV3
- Xception

Bu modellerin karşılaştırılması, hangi mimarinin kemik iliği hücre sınıflandırması için daha başarılı olduğunu görmeyi sağlar.

## 6. Önerilen Model: BM-CustomNet

Projede ayrıca özgün bir CNN modeli tasarlanmıştır. Bu model BM-CustomNet olarak adlandırılmıştır.

BM-CustomNet yapısında şu katmanlar bulunur:

- Conv2D
- BatchNormalization
- MaxPooling2D
- Dropout
- Dense
- Softmax

BatchNormalization eğitimi daha kararlı hale getirir. Dropout ise overfitting riskini azaltmak için kullanılır.

## 7. Eğitim Ayarları

Planlanan eğitim parametreleri:

- Optimizer: Adam
- Learning rate: 0.0001
- Batch size: 32
- Epoch: 20-30
- Loss function: Categorical Crossentropy

Bu değerler başlangıç ayarlarıdır. Daha sonra parametre optimizasyonu ile farklı değerler test edilebilir.

## 8. Performans Değerlendirme

Model başarısını değerlendirmek için şu metrikler kullanılacaktır:

- Accuracy
- Precision
- Recall
- F1-score
- AUC

Ayrıca confusion matrix ile modelin hangi sınıflarda hata yaptığı incelenebilir. ROC eğrileri ve AUC değerleri de sınıflandırma başarısını daha detaylı analiz etmek için kullanılabilir.

## 9. Cross Validation ve Ablation Testleri

Modelin genellenebilirliğini ölçmek için 5-Fold Cross Validation uygulanabilir.

Ablation testleri ile modeldeki bileşenlerin katkısı analiz edilir:

- Data augmentation ile ve olmadan
- Dropout ile ve olmadan
- BatchNormalization ile ve olmadan

Bu testler, model performansına hangi bileşenin ne kadar katkı sağladığını gösterir.

## 10. Web Uygulaması

Projede Streamlit ile bir web uygulaması hazırlanmıştır.

Uygulama akışı:

1. Kullanıcı hücre görüntüsü yükler.
2. Görüntü 224x224 piksele dönüştürülür.
3. Görüntü normalize edilir.
4. Eğitilmiş model varsa tahmin yapılır.
5. Sonuç olarak sınıf adı, güven oranı ve ilk 3 tahmin gösterilir.

Egitilmis model dosyasi bulunmadigi durumda uygulama demo modunda calisir. Egitimden sonra `--export-app-model` secenegi ile en iyi model `models/bm_customnet.keras` konumuna aktarilir ve uygulama gercek tahmin moduna gecer.

## 11. Komiteye Açıklanacak Önemli Nokta

Bu proje calistirilabilir bir derin ogrenme sistemi olarak hazirlanmistir. Web arayuzu, veri indirme akisi, EDA raporlari, on isleme, model mimarileri, egitim deneyleri ve tahmin yapisi birlikte tasarlanmistir.

Gercek akademik sonuc uretmek icin Kaggle veri seti indirilmeli, once hizli baseline egitimi alinmali, ardindan model karsilastirmasi, ablation testleri ve cross validation sonuclari raporlanmalidir.

## 12. Kısa Sunum Metni

Bu projede kemik iliği hücre görüntülerini sınıflandırmak için derin öğrenme tabanlı bir sistem tasarlanmıştır. Problem, 21 sınıflı bir görüntü sınıflandırma problemidir. Görüntüler eğitimden önce 224x224 piksele dönüştürülmekte ve normalize edilmektedir.

Çalışmada hem transfer learning modellerinin hem de özel olarak tasarlanan BM-CustomNet modelinin karşılaştırılması hedeflenmiştir. Model başarısı accuracy, precision, recall, F1-score ve AUC metrikleri ile değerlendirilecektir.

Ayrıca Streamlit kullanılarak bir web uygulaması geliştirilmiştir. Kullanıcı bir hücre görüntüsü yüklediğinde sistem görüntüyü işler ve eğitilmiş model bulunduğunda sınıf tahmini üretir. Mevcut sürüm prototip olarak çalışmaktadır ve model dosyası eklendiğinde gerçek tahmin yapabilecek yapıdadır.
