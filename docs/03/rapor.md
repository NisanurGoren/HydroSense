# Modeller, deney yürütme ve sonuçların karşılaştırılması

**Hazırlayan:** Zeynep Işıl Pelit (03)  
**Proje:** HydroSense – hidrolik pompa iç kaçağı sınıflandırması  
**Kapsam:** Kişisel PRD v1.2 içindeki model/eğitim akışı ve sonuçlar bölümü. Veri hazırlama, özellik çıkarma, ayrıntılı hata analizi ve enerji ölçüm yönteminin yazarları ilgili ekip üyeleridir. Bu metin ortak raporun yöntem, sonuçlar ve sınırlılıklar başlıklarına aktarılabilir.

## 1. Model tercihleri ve sabit ayarlar

RF, doğrusal olmayan ilişkileri ağaç topluluğuyla öğrenen bir karşılaştırma modelidir. KNN, ölçeklenmiş özellik uzayında yakın örneklerin sınıfını kullanır. RBF çekirdekli SVM ve çok katmanlı algılayıcı (MLP), farklı karar sınırlarının aynı veri bölmelerinde karşılaştırılmasını sağlar. Dört model aynı hedefi ve aynı bölmeleri kullanır. Hiperparametre araması yapılmamıştır.

| Model | Sabit ayarlar | Ölçekleme |
| --- | --- | --- |
| RF | n_estimators=150, random_state=42, n_jobs=1, max_features=sqrt | Yok |
| KNN | n_neighbors=5, weights=uniform, metric=minkowski, p=2 | Pipeline içinde StandardScaler |
| SVM | kernel=rbf, C=1, gamma=scale | Pipeline içinde StandardScaler |
| MLP | hidden_layer_sizes=(64,32), activation=relu, solver=adam, max_iter=400, early_stopping=False, random_state=42 | Pipeline içinde StandardScaler |

Diğer estimator ayarlarının tam kaydı `selection.json` içindedir. RF/KNN `src.classical.build(name)` ile oluşturulur. SVM/MLP çağrıları Nisanur'un `src.neural.build(name)` fonksiyonuna yönlendirilir. Her eğitimde yeni estimator oluşturulur. StandardScaler yalnız ilgili eğitim bölümüne uydurulur.

## 2. Eğitim ve seçim protokolü

Gerçek pakette 2205 döngü vardır. 1762 döngü geliştirme, 443 döngü bağımsız test için ayrılmıştır. Ayrıntılı gruplandırma ve bölme üretimi Beyza'nın bölümündedir. Eğitim modülü, `cycle_id` kümelerini ve bire bir eşleşmeyi denetler. Hedef, grup, kat ve kimlik sütunları X'e girmez. Grupların katlar arasında kesişmediği doğrulanır.

A seti 17 kanalın 68 istatistiksel özelliğini, B seti 17 kanalın genişletilmiş 93 özelliğini, C seti önceden belirlenmiş PS1, PS2, EPS1 ve FS1 kanallarının 29 özelliğini kullanır. Kimlik sütunu bu sayılara dahil değildir. C'nin ortak özellikleri B ile aynı ad ve değerlere sahiptir. C, test sonucuna göre seçilmiş bir kanal kümesi değildir.

İç kat k için eğitim maskesi `(fold >= 0) & (fold != k)`, doğrulama maskesi `fold == k` olarak uygulanır. Dört model × üç set × beş kat = 60 CV eğitimi yapılır. Her geliştirme kimliği her deneyin CV tahmin dosyasında bir kez bulunur.

Birincil aday en yüksek ortalama doğrulama Macro F1 ile seçilir. Eşitlikte sırasıyla yüksek şiddetli kaçak Recall, az kanal sayısı, artan set adı ve artan model adı kullanılır. Karşılaştırma yuvarlanmamış değerlerle yapılır. Özetlerde örnek standart sapma `ddof=1` ile hesaplanır. Seçim sonrası 12 yapılandırmanın her biri tüm geliştirme verisiyle yeniden eğitilir ve yalnız `fold=-1` satırlarında bir kez değerlendirilir. Böylece toplam 72 eğitim yapılır. Test sonuçları model seçimini veya sabit ayarları değiştirmek için kullanılmaz.

## 3. Çapraz doğrulama sonuçları

Aşağıdaki değerler beş katın ortalaması ± örnek standart sapmasıdır. Oranlar yüzde, standart sapmalar yüzde puan cinsindedir. P: makro precision; R: makro recall; R₂: şiddetli kaçak recall.

| Set | Model | Doğruluk | P | R | Macro F1 | R₂ |
| --- | --- | --- | --- | --- | --- | --- |
| A | RF | 99,03 ± 0,59 | 98,62 ± 0,80 | 98,66 ± 0,99 | 98,60 ± 0,93 | 97,93 ± 2,73 |
| A | KNN | 90,30 ± 1,79 | 86,49 ± 2,94 | 86,71 ± 2,62 | 86,38 ± 2,74 | 81,58 ± 7,06 |
| A | SVM | 96,48 ± 1,16 | 95,05 ± 1,62 | 94,88 ± 1,70 | 94,81 ± 1,64 | 91,61 ± 5,25 |
| A | MLP | 98,75 ± 0,55 | 98,17 ± 0,80 | 98,25 ± 0,91 | 98,20 ± 0,85 | 96,72 ± 2,24 |
| B | RF | 99,37 ± 0,65 | 99,11 ± 0,88 | 99,17 ± 0,99 | 99,12 ± 0,96 | 99,47 ± 1,18 |
| B | KNN | 88,15 ± 2,72 | 83,80 ± 4,23 | 83,41 ± 4,80 | 83,24 ± 4,63 | 75,50 ± 10,98 |
| B | SVM | 96,32 ± 1,30 | 94,76 ± 1,95 | 95,08 ± 1,34 | 94,81 ± 1,64 | 92,12 ± 5,06 |
| B | MLP | 99,09 ± 0,61 | 98,67 ± 0,90 | 98,96 ± 0,68 | 98,81 ± 0,77 | 98,74 ± 0,88 |
| C | RF | 99,55 ± 0,43 | 99,34 ± 0,62 | 99,48 ± 0,53 | 99,40 ± 0,57 | 99,75 ± 0,56 |
| C | KNN | 91,06 ± 5,86 | 88,41 ± 6,88 | 89,27 ± 5,23 | 88,50 ± 6,27 | 86,71 ± 3,49 |
| C | SVM | 98,12 ± 1,78 | 97,38 ± 2,42 | 97,93 ± 1,92 | 97,61 ± 2,23 | 98,50 ± 2,71 |
| C | MLP | 99,32 ± 0,71 | 99,02 ± 1,01 | 99,24 ± 0,71 | 99,12 ± 0,87 | 99,24 ± 1,13 |

CV birincil adayı **C–RF** olmuştur. Ortalama Macro F1 **%99,40 ± 0,57 yüzde puan**, şiddetli kaçak Recall **%99,75 ± 0,56 yüzde puan** olarak hesaplanmıştır. Bu değerler nihai test sonucundan ayrı değerlendirilmelidir.

![CV Macro F1 karşılaştırması](figures/cv_macro_f1.png)

## 4. Bağımsız test sonuçları

Test kümesi 443 döngü içerir. Gerçek sınıf destekleri kaçak yok=243, zayıf kaçak=100 ve şiddetli kaçak=100'dür. Aşağıdaki sonuçlar bağımsız test oranlarıdır (%).

| Set | Model | Doğruluk | P | R | Macro F1 | R₂ |
| --- | --- | --- | --- | --- | --- | --- |
| A | RF | 99,55 | 99,33 | 99,33 | 99,33 | 99,00 |
| A | KNN | 88,26 | 83,79 | 84,43 | 84,04 | 78,00 |
| A | SVM | 95,49 | 93,68 | 93,73 | 93,64 | 88,00 |
| A | MLP | 95,26 | 93,93 | 96,53 | 94,99 | 99,00 |
| B | RF | 99,77 | 99,86 | 99,67 | 99,76 | 99,00 |
| B | KNN | 88,04 | 83,43 | 83,90 | 83,62 | 82,00 |
| B | SVM | 96,39 | 94,99 | 95,45 | 95,20 | 95,00 |
| B | MLP | 95,26 | 94,06 | 96,73 | 95,11 | 99,00 |
| C | RF | 99,32 | 99,19 | 99,00 | 99,10 | 98,00 |
| C | KNN | 88,04 | 83,71 | 85,47 | 84,47 | 83,00 |
| C | SVM | 95,71 | 94,21 | 96,81 | 95,36 | 99,00 |
| C | MLP | 97,07 | 96,07 | 98,02 | 96,94 | 100,00 |

Önceden seçilmiş C–RF'nin test Macro F1 değeri **%99,10**, doğruluğu **%99,32**, şiddetli kaçak Recall değeri **%98,00**'dir. C–RF, 443 örneğin 440'ını doğru sınıflandırmıştır. Şiddetli kaçakların 98/100'ünü yakalamış, birini kaçak yok ve birini zayıf kaçak olarak sınıflandırmıştır. Zayıf kaçaklardan birini şiddetli kaçak olarak tahmin etmiştir. Ayrıntılı hata koşulları Nisanur'un analiz bölümüne aittir.

B–RF'nin test Macro F1 değeri %99,76 ile C–RF'den yüksektir. Bu gözlem, CV ile kilitlenen C–RF seçimini değiştirmez. Testten sonra B–RF'yi birincil aday yapmak, bağımsız test verisini seçim sürecine dahil ederdi.

## 5. Özellik katkısı ve kanal azaltımı

B−A genişletilmiş özellik grubunun toplu etkisini, C−B kanal azaltımının aynı modeldeki etkisini gösterir. Tek başına FFT'nin etkisi bu deneyden ayrıştırılamaz. Aşağıdaki farklar yüzde puandır. Eşik her satır için C−B ≥ −2 yüzde puandır.

| Aşama | Model | Metrik | B−A (yp) | C−B (yp) | Eşik |
| --- | --- | --- | --- | --- | --- |
| cv | RF | f1_macro | 0,52 | 0,28 | Sağlandı |
| cv | RF | recall_2 | 1,54 | 0,28 | Sağlandı |
| cv | KNN | f1_macro | -3,15 | 5,27 | Sağlandı |
| cv | KNN | recall_2 | -6,08 | 11,21 | Sağlandı |
| cv | SVM | f1_macro | 0,00 | 2,79 | Sağlandı |
| cv | SVM | recall_2 | 0,51 | 6,38 | Sağlandı |
| cv | MLP | f1_macro | 0,61 | 0,32 | Sağlandı |
| cv | MLP | recall_2 | 2,01 | 0,50 | Sağlandı |
| test | RF | f1_macro | 0,43 | -0,67 | Sağlandı |
| test | RF | recall_2 | 0,00 | -1,00 | Sağlandı |
| test | KNN | f1_macro | -0,43 | 0,85 | Sağlandı |
| test | KNN | recall_2 | 4,00 | 1,00 | Sağlandı |
| test | SVM | f1_macro | 1,55 | 0,16 | Sağlandı |
| test | SVM | recall_2 | 7,00 | 4,00 | Sağlandı |
| test | MLP | f1_macro | 0,12 | 1,82 | Sağlandı |
| test | MLP | recall_2 | 0,00 | 1,00 | Sağlandı |

Dört modelin her birinde CV ve test için iki metriğin de koşulu sağlanmıştır. Toplam **16/16 satır bayrağı 1**'dir. Dolayısıyla dört kanal, PRD'deki önceden belirlenmiş pratik performans yakınlığı eşiğini bütün modellerde sağlamıştır. Bu ifade istatistiksel eşdeğerlik kanıtı veya dört kanalın tüm makinelerde en iyi seçim olduğu anlamına gelmez.

RF için testte C−B Macro F1 farkı **−0,67 yüzde puan**, şiddetli kaçak Recall farkı **−1,00 yüzde puan**'dır. CV'de aynı farklar sırasıyla **+0,28** ve **+0,28 yüzde puan**dır.

B−A katkısı bütün modellerde aynı değildir. Örneğin KNN'nin CV Macro F1 değeri B'de A'ya göre 3,15 yüzde puan azalırken C'de B'ye göre 5,27 yüzde puan artmıştır. Daha fazla özellik eklemek bu deneyde her modelin başarısını artırmamıştır. KNN'nin C setindeki CV Macro F1 standart sapması 6,27 yüzde puandır ve sonuçların katlara duyarlılığını gösterir. Testte MLP'nin C setinde şiddetli kaçak Recall değerinin %100 olması, önceden kaydedilmiş CV seçimini değiştirmez.

![Kanal azaltımının iki metriğe etkisi](figures/set_deltas.png)

## 6. Eğitim süreleri ve enerjiyle ayrımı

`fit_s`, `perf_counter` ile yalnız estimator.fit çağrısında geçen duvar saatini kaydeder. Süre, enerji veya karbon ölçümü değildir. CV süresi ortalama ± örnek standart sapma, test süresi tek son eğitim süresidir (saniye).

| Set | Model | CV fit süresi (s) | Son eğitim (s) |
| --- | --- | --- | --- |
| A | RF | 0,70 ± 0,04 | 0,45 |
| A | KNN | 0,01 ± 0,00 | 0,00 |
| A | SVM | 0,05 ± 0,01 | 0,05 |
| A | MLP | 1,94 ± 0,17 | 0,77 |
| B | RF | 0,76 ± 0,06 | 0,36 |
| B | KNN | 0,01 ± 0,00 | 0,00 |
| B | SVM | 0,09 ± 0,01 | 0,05 |
| B | MLP | 1,82 ± 0,42 | 0,52 |
| C | RF | 0,44 ± 0,02 | 0,25 |
| C | KNN | 0,01 ± 0,00 | 0,00 |
| C | SVM | 0,03 ± 0,01 | 0,03 |
| C | MLP | 1,11 ± 0,23 | 0,46 |

Pakette 15 ölçüm etiketi için üçer tekrar olmak üzere 45 enerji kaydı bulunur ve hepsinin durumu `ok`'dir. Özellik çıkarma ile model eğitimi ayrı tutulur. Enerji/karbonun donanım, yazılım sürümü, tekrar sayısı ve ölçüm yöntemiyle birlikte yorumlanması Mert'in bölümünde tamamlanmalıdır. Paket tek başına ölçüm cihazı/donanım notunu içermediği için burada genel enerji tasarrufu iddiası kurulmamıştır.

## 7. Doğrulama ve sınırlılıklar

Paket kontrolünde 12 CV ve 12 test deneyinin tahmin kimlikleri, etiketleri ve katları bölmelerle karşılaştırılmıştır. Beş metrik tahminlerden yeniden hesaplanmış ve runs/özet tablolarıyla uyuşmuştur. Seçim sırası, B−A/C−B farkları, örnek standart sapmalar ve kayıtlı CV dosya özetleri kontrol edilmiştir. Test durumu `completed`'dır. Sonuç üretmek amacıyla bağımsız test yeniden çalıştırılmamıştır.

- Sonuçlar aynı hidrolik deney düzeneğinin grup tabanlı bölmelerindeki genellemeyi gösterir. Farklı makine veya gelecekteki arıza zamanına doğrudan genellenemez.
- Dört kanallı C seti önceden belirlenmiş fiziksel hipotezdir. En iyi dört kanalı arayan bir optimizasyon yapılmamıştır.
- Kat standart sapmaları belirsizliğin bir göstergesidir; güven aralığı veya istatistiksel eşdeğerlik testi değildir.
- 100 şiddetli kaçak örneğinde iki hata vardır. %98 Recall hatasız veya güvenlik garantili sistem anlamına gelmez.
- İsteğe bağlı kanal grubu permütasyon analizi uygulanmamıştır. Tek kanalın nedensel önemi konusunda sonuç çıkarılmaz.
- Enerji/hacim özellikleri sabit sürede ortalamaların doğrusal katıdır. Bu tekrar özellikle uzaklığa dayalı KNN'nin davranışını etkileyebilir.

## 8. Kaynaklar ve izlenebilirlik

1. HydroSense ortak PRD v1.2, §§3–6 ve §8; Işıl kişisel PRD v1.2, rapor/sunum ve teslim listesi.
2. Beyza'nın paylaştığı `HydroSense_deney_sonuclari.zip`: `splits.csv`, `cv_summary.csv`, `selection.json`, `test_summary.csv`, `set_deltas.csv`, `runs/`, `predictions/`, `cv_contract.json`, `test_status.json` ve `energy.csv`.
3. Proje kodu: `src/classical.py`, `src/neural.py`, `src/train.py`; veri ve özellik yöntemleri ilgili sahiplerinin bölümlerinde açıklanır.

Kaynak ZIP SHA-256: `11cb16e4e1969ec1b13c3e6a7d9a95b3df524e73580102e24ac0798f287bf7bd`.

Bu bölüm dışarıdan yeni deney, hiperparametre araması veya yeni model içermemektedir. Gösterim dışında hesaplamalarda yuvarlama yapılmamıştır.
