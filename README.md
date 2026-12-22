# HydroSense

HydroSense, hidrolik pompanın iç kaçağını üç sınıfta belirlemeyi amaçlayan bir makine öğrenmesi dönem projesidir.

**Araştırma sorusu** — Basınç, debi ve güçten türetilen özellikler temel istatistiklere ne katıyor? Ölçüm kanallarını 17'den 4'e indirmek Macro F1, şiddetli kaçak duyarlılığı ve hesaplama enerjisini nasıl etkiliyor?

## Projenin durumu

Gerçek UCI verisinde 12 set-model çifti için 60 çapraz doğrulama (CV) katı ve 12 bağımsız test değerlendirmesi tamamlandı. **CV ile seçilen C-RF**, dört kanalla bağımsız testte 443 döngünün 440'ını doğru sınıflandırdı. 100 şiddetli kaçağın 98'ini yakaladı.

| Yapılandırma | CV Macro F1 | CV Recall 2 | Test Macro F1 | Test Recall 2 |
|---|---:|---:|---:|---:|
| A-RF | 0,986034 | 0,979342 | 0,993333 | 0,99 |
| B-RF | 0,991192 | 0,994737 | 0,997640 | 0,99 |
| C-RF | 0,994027 | 0,997500 | 0,990957 | 0,98 |

B-RF testte en yüksek Macro F1 değerini aldı. Model seçimi CV aşamasında tamamlandığı için birincil aday C-RF olarak korundu. Dört modelde de C−B farkı hem CV hem testte iki ölçüt için −0,02 veya üzerinde kaldı. PRD'nin bu pratik yakınlık ölçütü istatistiksel eşdeğerlik kanıtı sunmaz.

### Enerji ölçümü

Üçer ölçümün medyanlarına göre B'den C'ye geçişte özellik çıkarma enerjisi %51,84, RF eğitim enerjisi %31,97 azaldı. Özellik çıkarma süresine dosya okuma dahildir. Tahmin enerjisi ölçülmedi.

**Süre sınırlılığı** — 45 kaydın 9'u, A/B/C setlerindeki tüm KNN eğitim ölçümleri, 15 saniye hedefinin altında kaldı (10,03–14,47 sn). Bu kayıtlar korundu. KNN enerji karşılaştırmaları kısa ölçüm süreleri nedeniyle temkinli yorumlanmalıdır. Ayrıntılar [Beyza'nın veri ve entegrasyon raporunda](docs/01/rapor.md) yer alır.

## Veri kaynağı ve dizinler

[UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) · [DOI 10.24432/C5CW21](https://doi.org/10.24432/C5CW21) · [ZIP indir](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip)

Arşivdeki TXT dosyalarını doğrudan `data/raw/` altına çıkarın. Her satır, 60 saniyelik bir döngüyü temsil eder. Dosyaların satır sırasını koruyun.

```text
HydroSense/
├── data/raw/
│   ├── profile.txt
│   ├── PS1.txt … PS6.txt, EPS1.txt
│   ├── FS1.txt, FS2.txt
│   ├── TS1.txt … TS4.txt, VS1.txt
│   ├── CE.txt, CP.txt, SE.txt
│   └── description.txt, documentation.txt
├── artifacts/
├── docs/01/veri_sozlugu.md
├── src/
└── tests/
```

## Windows PowerShell kurulumu

Python 3.12 gereklidir. Komutları proje kökünde çalıştırın. Mevcut bir 3.12 sanal ortamınız varsa oluşturma adımını atlayın.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Gerçek veri kalite analizi

```powershell
.\.venv\Scripts\python.exe -m src.data
```

2205 döngüde 17 kanala ait 96.314.400 ölçüm kontrol edildi. Boyut hatası, eksik veya sonsuz ölçüm bulunmadı. Kanal bazında IQR sınırlarını aşan değerler yalnızca raporlandı. Tekrarlanan koşullar ve tüm ölçümler korundu. Ayrıntılar [veri sözlüğünde](docs/01/veri_sozlugu.md) bulunur.

| profile.txt üçüncü sütunu | Döngü | Pay |
|---|---:|---:|
| 0 · Kaçak yok | 1221 | %55,37 |
| 1 · Zayıf kaçak | 492 | %22,31 |
| 2 · Şiddetli kaçak | 492 | %22,31 |

## Veri bölme yöntemi

İlk dört profil alanından biri değiştiğinde yeni bir ardışık grup başlar. Kararlılık bayrağı tek başına grubu değiştirmez. 194 grup üzerinde dış ve iç bölmeler için beş katlı StratifiedGroupKFold kullanıldı. Karıştırma açık, tohum 42 ve ilk geçerli dış kat 0'dır.

Bağımsız testte 443 döngü (`fold=-1`), geliştirmede 1762 döngü vardır. İç tur k için k doğrulama, diğer dört geliştirme katı eğitim verisidir. Her geliştirme döngüsü bir kez doğrulanır. Test grupları model seçimine katılmaz.

## Özellik setleri ve modeller

| Set | Kanallar | Sinyal | Fiziksel | cycle_id dahil sütun |
|---|---|---:|---:|---:|
| A | Tüm kanallar | 68 | 0 | 69 |
| B | Tüm kanallar | 89 | 4 | 94 |
| C | PS1, PS2, EPS1, FS1 | 25 | 4 | 30 |

Her kanalda mean, std, min ve max kullanılır. B ve C'de 100 Hz kanallara rms, dominant_hz ve entropy eklenir. Son dört fiziksel sütun sırasıyla `EPS1__energy_wh`, `FS1__volume_l`, `PS1__delta_bar` ve `FS1__delta_lpm` olur. C'deki ortak değerler B ile döngü bazında karşılaştırılır.

Her set için sırasıyla rastgele orman (rf), k en yakın komşu (knn), destek vektör makinesi (svm) ve çok katmanlı algılayıcı (mlp) çağrılır.

## Otomatik testler

Veri hazırlama ve entegrasyon testleri geçici dizinlerde yapay veriler kullanır. Gerçek deney bulguları `artifacts/` altındaki kayıtlarla doğrulandı.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.main --help
```

## Yeni bir deney için çalıştırma sırası

**Mevcut deney tamamlandı.** `test_status.json` değeri `completed` ise kilidi koruyun ve mevcut sonuçları kullanın. Aşağıdaki komutlar yalnızca yeni, ayrı bir çalışma dizinindeki deney akışını belgeler. Enerji komutu mevcut CSV'ye satır ekler.

```powershell
.\.venv\Scripts\python.exe -m src.main --phase cv
.\.venv\Scripts\python.exe -m src.main --phase test
.\.venv\Scripts\python.exe -m src.main --phase energy
```

1. CV aşamasında 12 yapılandırma tamamlandıktan sonra seçim bir kez yapılır. Kat döngüsünü eğitim modülü yürütür.
2. Bağımsız testten önce seçimi ve CV kaydını kontrol edin. Tüm 12 yapılandırma birer kez değerlendirilir. Sonuçlara göre model veya hiperparametre değiştirmeyin. Başlamış veya tamamlanmış test tekrar çalıştırılamaz. Kesintide durum kaydını ve kısmi sonuçları ekipçe inceleyin.
3. Enerji ölçümünü tek başına çalıştırın. Eş zamanlı eğitim başlatmayın. Bu aşama CV veya test çalıştırmaz.

## Çıktılar ve tekrarlanabilirlik

| Aşama | artifacts/ içeriği |
|---|---|
| Gerçek veri analizi | classes.csv, data_quality.csv, groups.csv, splits.csv, fold_summary.csv, split_metadata.json |
| Özellik entegrasyonu | features_A.csv, features_B.csv, features_C.csv |
| CV ve seçim | cv_summary.csv, selection.json, cv_contract.json |
| Eğitim ve değerlendirme | runs/ ve predictions/ altında her aşama için 12'şer CSV, test_summary.csv, set_deltas.csv, test_status.json |
| Enerji | energy.csv |

Sürümler requirements.txt içinde sabittir. Profil özeti, tohum ve grup bilgileri split_metadata.json içinde tutulur. Aynı çalışma dizininde aşamaları eş zamanlı yürütmeyin. Ham veriyi ve deney çıktılarını Git'e eklemeyin.

`cv_contract.json` bölme ve seçim dosyalarının SHA-256 özetlerini, sıralı sütun adlarını ve `feature_sha256` altında A, B, C tablolarının ayrı özetlerini saklar. Özet için satırlar cycle_id ile, özellikler adlarıyla sıralanır. Tam değerler ondalık tamsayı, kesirler kayıpsız onaltılık kayan nokta biçiminde yazılır. Modelin sütun sırası ayrıca denetlenir. Test öncesinde yeniden üretilen tablolarda tek bir değer bile değişirse dosyalar yayımlanmadan ve eğitim başlamadan işlem durur. Eski CV kaydında özetler eksikse bağımsız test henüz başlamamışken CV'yi yeniden çalıştırın.

## Deney kayıtlarının korunması

CV ve test özetlerinin her biri 12 yapılandırma, `set_deltas.csv` ise 16 karşılaştırma içerir. 21.144 CV ve 5.316 test tahmininden yeniden hesaplanan beş metrik, kayıtlı değerlerle eşleşti. `HydroSense_deney_sonuclari.zip` içindeki 64 dosya denetim sırasında yerel çıktılarla birebir eşleşti. Sonuç arşivi ve kaynak kod paketi ayrı teslimlerdir.

CV başlamadan önce önceki seçim, sözleşme ve deney çıktıları denetlenir. CV sırasında `cv_pending.json` bulunur. Seçim başarıyla tamamlanınca bu kayıt `cv_contract.json` olur. Sözleşme, mevcut sonuç ve tahmin CSV'lerinin yollarını ve SHA-256 özetlerini de saklar. LF ve CRLF satır sonları eşdeğer kabul edilir. Bağımsız testten önce dosya eklenmesi, silinmesi veya içerik değişmesi işlemi durdurur.

Kesintiden sonra bekleyen CV kaydını ve kısmi çıktıları birlikte koruyun. Bağımsız teste hiç başlanmadığını doğruladıktan sonra gerekiyorsa aynı girdilerle temiz bir çalışma dizininde yeni CV başlatın. Eski kayıtları silmeyin. Test kilidi varken yeni CV de engellenir. Kayıtlı deney varsa doğrudan veri hazırlama mevcut bölmeleri karşılaştırır ve dosyaları yeniden yazmaz.

## Bağımsız test kesintisinden kurtarma

İlk eğitim çağrısından önce `artifacts/test_status.json` yalnızca dosya yoksa oluşturulur. Özetleme başarıyla bitene kadar durum `started` kalır. Dosyanın varlığı, içerik bozulsa bile tekrar çalıştırmayı engeller.

1. Çalışan işlemin durduğunu doğrulayın. Durum kaydını, CV sözleşmesini, seçim dosyasını, günlükleri ve kısmi çıktıları birlikte yedekleyin. Kilidi silmeyin.
2. `completed` durumunda mevcut sonuçları kullanın. `started` veya okunamayan bir kayıtta Beyza ve Işıl hangi yapılandırmaların bağımsız teste eriştiğini günlük ve tahminlerden kontrol etmelidir.
3. Yalnızca özetleme eksikse doğrulanmış tam sonuçlardan eğitim modülünün özetini yeniden üretin. Kısmi veya belirsiz sonuçlarda otomatik devam yoktur. Testi baştan çalıştırmayın. Eksik yapılandırmalar için ekipçe ayrı bir kurtarma planı hazırlayın.
4. Hiçbir test çağrısının başlamadığı kanıtlanırsa ekip onayıyla durum dosyasını arşive taşıyıp aynı CV kaydıyla testi başlatabilirsiniz.

## Ekip görev dağılımı

| Sorumlu | Görev |
|---|---|
| Beyza Ayan (01) | Veri hazırlama, doğrulama bölmeleri, ana program, entegrasyon testleri, sonuç denetimi, kod paketi ve ortak rapor koordinasyonu |
| Elif (02) | Sinyal özellikleri ve özelliklerin birleştirilmesi |
| Işıl (03) | Modeller, eğitim, seçim ve set karşılaştırmaları |
| Nisanur (04) | Metrikler, hata analizi, performans görselleri ve ortak sunum |
| Mert (05) | Fiziksel özellikler, enerji ve karbon hesapları |

## Bilinen sınırlılıklar

Sınıflar dengesizdir. Aynı koşul farklı zamanlarda ayrı gruplarda bulunabilir. B−A farkı fiziksel özelliklerle ek sinyal özelliklerinin ortak etkisini gösterir. Sensör önbelleği yol, dosya boyutu ve değişiklik zamanına dayanır. CV sözleşmesi Git commit kimliğini içermediğinden ortam kayıtlarını sonuçlarla birlikte saklayın.

PR hedefi `develop`.
