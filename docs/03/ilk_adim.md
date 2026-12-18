# Işıl - ilk bağımsız adım

Dal: `feature/03-models`; başlangıç ve PR hedefi: `develop`.
Kapsam: kişisel PRD §1, adım 1-4. Yalnız `src/classical.py`,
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

## Sonraki adım ve sınırlar

`summarize()`, `deltas()` ve isteğe bağlı permütasyon analizi henüz yoktur.
Gerçek sinyal/fiziksel özellik tablolarıyla sonuç üretilmedi. Seçim kodunun
geliştirilmesi bağımsız tamamlandı; gerçek seçim için 12 gerçek CV sonucu
gerekir. Sonraki adım aynı dalda kişisel PRD §2 adım 5 kapsamındaki test
özeti ve set farklarının hesaplanmasıdır.
