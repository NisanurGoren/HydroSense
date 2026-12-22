## Fiziksel Özellikler, Hesaplama Enerjisi ve Karbon Ayak İzi Analizi (05 / Mert)

### 1. Fiziksel Özelliklerin Tanımı ve Yorumu
Hidrolik sistemin 60 saniyelik çalışma döngülerindeki fiziksel davranışını açıklamak amacıyla motor elektrik gücü (`EPS1`, $100\text{ Hz}$), hacimsel debi (`FS1`, $10\text{ Hz}$) ve ana hat basıncı (`PS1`, $100\text{ Hz}$) kanallarından dört fiziksel özellik türetilmiştir. Set A yalnızca temel istatistiksel özellikleri içerdiğinden bu özellikler Set B ve Set C modellerine eklenmiştir.

* **Döngü Elektrik Enerjisi (`EPS1_energy_wh`):** $60\text{ s}$ boyunca elektrik motorunun tükettiği toplam enerjiyi Watt-saat ($\text{Wh}$) cinsinden ifade eder:
  $$\text{EPS1\_energy\_wh} = \frac{\sum_{i=1}^{6000} P_i}{100 \times 3600}$$
* **Döngü Pompalanan Hacim (`FS1_volume_l`):** $60\text{ s}$ boyunca sistemden geçen toplam akışkan hacmini Litre ($\text{L}$) cinsinden verir ($Q_i$ birimi $\text{L/dk}$):
  $$\text{FS1\_volume\_l} = \frac{\sum_{i=1}^{600} Q_i}{10 \times 60}$$
* **Döngü İçi Basınç Değişimi (`PS1_delta_bar`):** Döngünün son $5\text{ s}$ ($500$ ölçüm) ortalaması ile ilk $5\text{ s}$ ($500$ ölçüm) ortalaması arasındaki farktır. İki farklı sensör noktası arasındaki basınç düşümü olarak değil, döngü başı ve sonu arasındaki zamansal basınç değişimi olarak yorumlanmalıdır.
* **Döngü İçi Debi Değişimi (`FS1_delta_lpm`):** Döngünün son $5\text{ s}$ ($50$ ölçüm) ortalaması ile ilk $5\text{ s}$ ($50$ ölçüm) ortalaması arasındaki farktır ($\text{L/dk}$). Bu değişimde pompa iç kaçağı ile birlikte çevrim içi yük geçişlerinin etkisi birlikte bulunabilir.

**Ortalamalarla Orantı İlişkisi:** Veri setindeki her döngü sabit $60\text{ s}$ süreli olduğundan, toplam enerji (`EPS1_energy_wh`) ve toplam hacim (`FS1_volume_l`), ilgili sensör kanallarının döngü ortalamalarının (`EPS1_mean` ve `FS1_mean`) sabit katsayılı doğrusal birer dönüşümüdür. Bu değişkenler modele bağımsız bir bilgi kazancı eklemekten ziyade, sonuçların fiziksel büyüklüklerle doğrudan yorumlanabilmesi amacıyla modele dahil edilmiştir.

---

### 2. Hesaplama Enerjisi ve Karbon Ayak İzi Ölçüm Yöntemi
Çalışmada **bilgisayarın yapay zeka hesaplama enerjisi**, hidrolik sistemdeki **elektrik motorunun döngü enerjisinden** (`EPS1_energy_wh`) ayrı olarak ölçülmüş ve raporlanmıştır.

* **Ölçüm Protokolü:** Ölçümler tek bir bilgisayarda (HP Victus 15.6", Windows, Python 3.12.10, şebeke elektriğine bağlı sabit güç ayarı) `CodeCarbon` kütüphanesinin `OfflineEmissionsTracker` modülü ile gerçekleştirilmiştir. Veri sızıntısını önlemek için yalnızca geliştirme satırları (`fold != -1`) kullanılmış, ayrılmış test verisi (`fold == -1`) ölçüm dışında tutulmuştur.
* **Isınma ve Tekrar Kalibrasyonu:** 3 özellik çıkarma işlemi (`features_A`, `features_B`, `features_C`) ve 12 model-set eğitimi (`fit_{set}_{model}`) için önce tek seferlik ısınma turu (*warm-up*) yapılmış, ardından her işlemin en az $15\text{ s}$ sürmesini sağlayacak tekrar sayısı (`repeats`) sabitlenerek 3'er bağımsız deneme (`trial` 1–3) kaydedilmiştir.
* **Karbon Emisyon Katsayısı:** Türkiye elektrik dağıtım hattı ortalama emisyon faktörü olarak T.C. Enerji ve Tabii Kaynaklar Bakanlığı (ETKB) 2023 Bilgi Formu'ndaki **$0{,}469\text{ kg CO}_2\text{e/kWh}$** ($469\text{ g CO}_2\text{e/kWh}$) referans değeri kullanılmıştır:
  $$\text{g CO}_2\text{e} = \text{kWh} \times 469$$

---

### 3. Deneysel Enerji ve Karbon Sonuçları
*(Not: Aşağıdaki tablo, ekip modülleri birleşip `artifacts/energy.csv` dosyasında 45 kayıt üretildikten sonra 3 denemenin medyan ve min–maks aralığı ile doldurulacaktır.)*

| Görev Etiketi (`tag`) | Tekrar (`repeats`) | Medyan Süre ($\text{s}$) | Medyan Enerji ($\text{kWh/çalıştırma}$) | Enerji Aralığı (Min–Maks $\text{kWh}$) | Medyan Karbon ($\text{g CO}_2\text{e/çalıştırma}$) | Durum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `features_A` | - | - | - | - | - | Bekleniyor |
| `features_B` | - | - | - | - | - | Bekleniyor |
| `features_C` | - | - | - | - | - | Bekleniyor |
| `fit_A_rf` | - | - | - | - | - | Bekleniyor |
| `fit_A_knn` | - | - | - | - | - | Bekleniyor |
| `fit_A_svm` | - | - | - | - | - | Bekleniyor |
| `fit_A_mlp` | - | - | - | - | - | Bekleniyor |
| `fit_B_rf` | - | - | - | - | - | Bekleniyor |
| `fit_B_knn` | - | - | - | - | - | Bekleniyor |
| `fit_B_svm` | - | - | - | - | - | Bekleniyor |
| `fit_B_mlp` | - | - | - | - | - | Bekleniyor |
| `fit_C_rf` | - | - | - | - | - | Bekleniyor |
| `fit_C_knn` | - | - | - | - | - | Bekleniyor |
| `fit_C_svm` | - | - | - | - | - | Bekleniyor |
| `fit_C_mlp` | - | - | - | - | - | Bekleniyor |

*(Grafik gösterimi: `docs/05/enerji.png`)*

**Bulguların Yorumu:** Daha az kanal işlemek (Set C'de 17 kanal yerine 4 kanal kullanmak) yalnızca veri işleme ve model eğitimi sırasındaki bilgisayarın hesaplama enerjisini azaltır; hidrolik sistemdeki pompanın kendi elektrik tüketimini doğrudan düşürmez. Pompa elektrik tasarrufu, iç kaçağın erken tespiti ve bakım müdahalesiyle sağlanır.

---

### 4. Sınırlılıklar
1. **Ham Dosya Okuma Etkisi:** Özellik çıkarma enerjisine (`features_A/B/C`) ham `.txt` dosyalarının diskten okunma süreleri dahildir. Set C daha az kanal dosyası okuduğu için gözlenen enerji farkının bir kısmı hesaplama yükünden değil disk G/Ç (I/O) azalmasından kaynaklanabilir.
2. **Çıkarım (Inference) Enerjisinin Kapsam Dışı Olması:** Ölçümler yalnızca özellik çıkarma ve eğitim (`fit`) aşamalarını kapsamaktadır; canlı sistemdeki tekil döngü tahmin (*inference*) enerjisi ölçülmemiştir.
3. **Doğrusal Özellik Tekrarı:** Sabit $60\text{ s}$ döngü süresi nedeniyle `EPS1_energy_wh` ve `FS1_volume_l` sütunları döngü ortalamalarının doğrusal katıdır; bu durum özellikle mesafe tabanlı algoritmalarda (ör. KNN) aynı bilginin iki kez ağırlıklandırılmasına yol açabilir.
4. **Donanım Bağımlılığı:** Mutlak kWh ve süre değerleri ölçüm yapılan donanıma ve güç profiline özgüdür; farklı donanımlarda mutlak değerler değişebileceğinden değerlendirmede aynı bilgisayardaki göreli farklar esas alınmıştır.

---

### 5. Kaynaklar
* **Veri Seti:** Helwig, N., Pignanelli, E., & Schütze, A. (2015). *Condition monitoring of a complex hydraulic system using multivariate statistics*. 2015 IEEE International Instrumentation and Measurement Technology Conference (I2MTC), 210–215. (UCI Machine Learning Repository: Condition Monitoring of Hydraulic Systems).
* **Karbon Emisyon Katsayısı:** T.C. Enerji ve Tabii Kaynaklar Bakanlığı (ETKB). (2023). *Türkiye Elektrik Üretimi ve Elektrik Tüketim Noktası Emisyon Faktörleri Bilgi Formu* ($0{,}469\text{ kg CO}_2\text{e/kWh}$).
* **Enerji Ölçüm Yazılımı:** Courty, B., Schmidt, V., Luccioni, S., Goyal-Kamal, MarionCoutarel, Feld, B., ... & Sablayrolles, A. (2024). *mlco2/codecarbon: CodeCarbon Emissions Tracker*. Zenodo.