# Işıl - modeller, eğitim ve değerlendirme akışı

Dal: `feature/03-models`; başlangıç ve PR hedefi: `develop`.
Kapsam: kişisel PRD §1 adım 1-4 ve §2 adım 5. Yalnız `src/classical.py`,
`src/train.py`, `tests/test_train.py` ve bu kişisel belge eklenmiştir.

## Model oluşturma (Mert ve Nisanur için)

```python
from src.classical import build

rf = build("rf")
knn = build("knn")
```

Her çağrı yeni, eğitilmemiş estimator verir. RF ayarları:
`n_estimators=150, random_state=42, n_jobs=1`. KNN:
`StandardScaler` ve `KNeighborsClassifier(n_neighbors=5)` Pipeline.
`build("svm")` ve `build("mlp")`, Nisanur'un `src.neural.build` çağrısına
yönlendirilir. Bilinmeyen ad `ValueError` üretir.

## Çağrı ve çıktılar (Beyza için)

```python
from src.train import run

# Gerçek özellik ve bölme tabloları hazır olduğunda, depo kökünden:
run(features, splits, "rf", "A", "cv")
run(features, splits, "knn", "A", "cv")
# Son test ancak bütün CV deneyleri ve seçim kaydı tamamlandıktan sonra.
```

`features`: `cycle_id` ve yalnız sayısal özellikler.
`splits`: `cycle_id,y,group,fold`. Kimlik kümeleri eşit ve tekil olmalı.
Birleştirme bire birdir; giriş satır sırasına güvenilmez.
Etiket, grup, fold ve cycle_id modele özellik olarak verilmez.
Bir grup yalnız bir bölüme ait olmalı. Beş iç katın her birinde üç sınıf
bulunmalı; kullanılan eğitim/değerlendirme bölümleri ayrıca kontrol edilir.

CV'de eğitim `(fold >= 0) & (fold != k)`, doğrulama `fold == k`.
Her katta yeni estimator ve eğitim üzerinde öğrenilen ölçekleyici kullanılır.
Test aşamasında eğitim `fold >= 0`, değerlendirme `fold == -1`.
`run`, tekrar test kilidini yönetmez; bu kontrol mevcut `src.main` içindedir.
`perf_counter` yalnız `fit` süresini ölçer. Bu değer enerji ölçümü değildir.

Her deney iki dosyayı yeniler; satır eklemez:

| Yol | Sütunlar | Satır sayısı |
| --- | --- | --- |
| `artifacts/runs/A_rf_cv.csv` | set,model,fold,accuracy,precision_macro,recall_macro,f1_macro,recall_2,fit_s | 5 |
| `artifacts/predictions/A_rf_cv.csv` | cycle_id,set,model,fold,y_true,y_pred | Geliştirme örneği sayısı |
| `artifacts/runs/A_rf_test.csv` | Aynı runs başlığı; fold=-1 | 1 |
| `artifacts/predictions/A_rf_test.csv` | Aynı predictions başlığı; fold=-1 | Dış test örneği sayısı |

Adlar diğer set ve modellere aynı biçimde uygulanır. Eğitim/tahmin/skor
hatası mevcut deney dosyalarını değiştirmez. Artifacts Git'e eklenmez.
Gerçek veride satır ve 68/93/29 özellik boyutlarının kontrolü mevcut
`src.main` tarafından yapılır; `run` küçük yapay tabloları da kabul eder.

## Bağımsız doğrulama

Depo kökünden:

```bash
python -m pytest tests/test_train.py -q
python -m pytest -q
```

Testler elle belirlenmiş fold değerleriyle 36 satırlı üç sınıflı yapay tablo
kullanır. Altı dış test satırı, 30 geliştirme satırı vardır.
Her RF/KNN CV koşusu 5 metrik satırı ve 30 tahmin; test koşusu 1 metrik
satırı ve 6 tahmin üretir. Çıktılar pytest geçici dizinlerinde tutulur;
gerçek `artifacts/` sonuçlarına dokunulmaz. Yapay puanlar akademik sonuç değildir.

İndeks kaydıyla her katta eğitim ve değerlendirme kimlikleri doğrulanır.
04'ün metrikleri ve model oluşturma yolu yalnız ilgili testlerde geçici
olarak taklit edilir; üretim kodu gerçek modülleri çağırır.
RF ve KNN ayrıca gerçek estimator ve ortak metriklerle çalıştırılır.

Doğrulama ortamı: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3,
scikit-learn 1.8.0, pytest 9.2.0. Ortak requirements.txt değiştirilmedi;
depodaki sabitlenmiş sürümlerle temiz kurulum bu adımda sınanmadı.

## CV özeti ve model seçimi

```python
from src.train import select

select()  # Beyza'nın mevcut ana komutu CV sonunda zaten çağırır.
```

Girdi: `artifacts/runs/{A,B,C}_{rf,knn,svm,mlp}_cv.csv` biçiminde
12 dosya. Her dosya ortak runs şemasında tam beş satır ve tekil 0-4
katlarını içermelidir. Dosya adındaki set/model ile içerik uyuşmalıdır.
Metrikler sonlu ve [0,1], fit_s sonlu ve negatif olmayan değer olmalıdır.
Eksik veya geçersiz tek dosya bile seçimi durdurur; önceki özet ve seçim
doğrulama hatasında korunur. Model çıkarma istisnası otomatik uygulanmaz.

Çıktı `artifacts/cv_summary.csv`: 12 satır, 14 sütun. İlk iki sütun
set,model; ardından accuracy, precision_macro, recall_macro, f1_macro,
recall_2 ve fit_s için sırayla `_mean`, `_std` sütunları gelir.
Standart sapma `ddof=1` ile hesaplanır.

Seçim sırası: en yüksek f1_macro_mean, en yüksek recall_2_mean, daha az
kanal, artan set adı, artan model adı. Puanlar yuvarlanmadan karşılaştırılır.
Test dosyaları seçim sırasında okunmaz.

`artifacts/selection.json` anahtarları set, model, f1_macro_mean,
recall_2_mean ve params'tır. params altında 12 yapılandırmanın estimator
sınıfları ve bütün sabit parametreleri (Pipeline alt adımları dahil),
setlerin kanal/özellik sayıları ve seçim sırası kaydedilir.
Seçim sırasında estimator oluşturulur, eğitim yapılmaz.

Bu aşamanın testleri bilinen puanlara sahip 12 yapay CSV üretir;
özet, örnek standart sapma, bütün eşitlik kuralları, küçük puan farkı,
eksik/bozuk dosya ve mevcut ana komutun seçim kaydı sözleşmesi doğrulanır.

## Test özeti ve set farkları

```python
from src.train import summarize, deltas

summarize()  # Ana komut test sonunda çağırır; kendi içinde deltas() çağırır.
# Mevcut iki özetten karşılaştırmayı yeniden üretmek için:
deltas()
```

`summarize()` 12 adet `artifacts/runs/{set}_{model}_test.csv` okur.
Her dosya doğru set/model, ortak runs başlığı, tek satır ve fold=-1
içermelidir. CV ile aynı sayısal metrik/süre denetimleri uygulanır.
`artifacts/test_summary.csv` ortak runs şemasında 12 satır ve 9 sütundur.
Test özeti yazıldıktan sonra `deltas()` çağrılır. Hatalı girdi veya fark
hesabı hatasında önceki test özeti ve fark tablosu korunur.

`deltas()` tam ve tekil 12 set/model içeren CV ve test özetlerini okur.
CV için `_mean` değerleri, test için bağımsız test puanları kullanılır.
`artifacts/set_deltas.csv` başlığı:
`phase,model,metric,delta_b_a,delta_c_b,esik_ok`.
İki aşama × dört model × f1_macro/recall_2 = 16 satır üretilir.
Farklar aynı modelde B−A ve C−B'dir. `esik_ok`, C−B ≥ −0,02 ise 1,
aksi halde 0 olur. Ondalık değerlerin farkı Decimal ile hesaplanır;
−0,02 sınırında ikili kayan nokta hatasıyla yanlış bayrak üretilmez.
Puan veya farklar yuvarlanmaz. Bir modelin 'yakın' kabul edilmesi için
CV ve testteki iki metriğe ait dört bayrağın da 1 olması gerekir.
Bu pratik eşik, istatistiksel eşdeğerlik kanıtı değildir.

Testler sınır değerini, sınırın hemen altını, CV/test ayrımını,
12×9 ve 16×6 çıktı boyutlarını, eksik/bozuk sonuçların reddini ve kesinti
sonrası dosyaların korunmasını doğrular. Ek bütünleşme testi yapay veride
DummyClassifier kullanarak 60 CV + 12 son eğitim, seçim, özet ve fark
üretimini birlikte yürütür; gerçek performans iddiasında bulunmaz.

## Kalan işler ve sınırlar

### Güncel develop entegrasyonu (19 Aralık 2026)

`130bab8e04c51da949da5f4cb05b30232995466a` sürümündeki gerçek
`features.signal`, `physics.physical`, `features.combine` ve dört model
birlikte sınandı. `tests/test_train.py` içindeki
`test_real_feature_physics_and_four_model_integration` testi 17 kanalın
60 saniyelik şemasını koruyan 36 yapay döngü üretir. Yalnız testteki
N_CYCLES değeri küçültülür; ekip modüllerinin dosyaları değiştirilmez.

Gerçek RF, KNN, SVM ve MLP ile 60 CV + 12 son eğitim yapılır. A/B/C
boyutları 36×69, 36×94 ve 36×30; C'nin ortak değerleri B ile aynı,
fiziksel sütun isimleri çift alt çizgilidir. 12×14 CV özeti, 12×9 test
özeti ve 16×6 fark tablosu doğrulanır. Her model/set için 30 geliştirme
ve yalnız 6 dış test kimliği beklenir; test sonrası seçim değişmez.

Komut: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q`
(PowerShell'de bu iki ortam değişkeni `$env:` ile atanabilir; normal
`python -m pytest -q` çağrısı da desteklenir). Doğrulama sürümleri yukarıda
belirtilenlerle aynı; CodeCarbon 3.3.3 kullanıldı. Bu test enerji
benchmark'ı veya gerçek UCI performans ölçümü değildir.

GitHub, erişilebilir Library ve Drive aramalarında gerçek HydroSense
deney paketi bulunamadı. Gerçek veri sonuçlarının incelemesi için
Beyza'nın aynı sürümde ürettiği ortak paket gerekir: splits.csv,
cv_summary.csv, selection.json, cv_contract.json, test_summary.csv,
set_deltas.csv ve runs/predictions klasörleri. Enerji yorumu için ayrıca
energy.csv ve ölçüm ortamı bilgisi gerekir. Ortak gerçek bağımsız test
bu entegrasyon testi nedeniyle yeniden başlatılmaz.

Zorunlu model/eğitim/seçim/özet/fark kod akışı tamamlandı. Gerçek
sinyal/fiziksel özellik tablolarıyla 12 gerçek CV ve 12 bağımsız test
sonucu henüz üretilmedi. Sonraki çalışma gerçek veri entegrasyonunu
doğrulamak, kendi rapor/sonuç bölümünü ve slaytlarını hazırlamaktır.
İsteğe bağlı permütasyon analizi uygulanmadı. Ham veri, sonuç tabloları
ve enerji dosyaları bu PR'a eklenmez; diğer kişilerin koduna dokunulmaz.
