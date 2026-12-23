## Model Doğrulama ve Performans Değerlendirmesi

### Model doğrulama yaklaşımı

Hidrolik pompa iç kaçağının sınıflandırılmasında modellerin
genelleme başarısını değerlendirmek amacıyla grup tabanlı
çapraz doğrulama yöntemi benimsenmiştir. Aynı deney
koşullarında art arda gerçekleştirilen ölçümlerin benzer
özellikler taşıması nedeniyle veri bölme işlemi sırasında
grup bütünlüğü korunmuştur.

Toplam 2205 çalışma döngüsünün 1762'si (%79,91) geliştirme,
443'ü (%20,09) bağımsız test kümesine ayrılmıştır.
Geliştirme kümesi üzerinde beş katlı çapraz doğrulama
uygulanacak şekilde veri bölmeleri oluşturulmuştur.

Her doğrulama turunda dört kat eğitim, bir kat doğrulama
için kullanılmaktadır. Böylece geliştirme kümesindeki
her örnek bir kez doğrulama aşamasında yer almaktadır.
Tüm model ve özellik seti kombinasyonlarında aynı veri
bölmelerinin kullanılmasıyla karşılaştırmaların tutarlı
olması amaçlanmıştır.

Özellik ölçeklendirmesi gerektiren modellerde StandardScaler,
model ile birlikte bir Pipeline içerisinde tanımlanmıştır.
Ölçeklendirme parametreleri her doğrulama turunda yalnızca
ilgili eğitim bölümünden öğrenilmektedir. Bu işlem,
doğrulama ve test verilerine ait dağılım bilgilerinin
eğitim sürecine aktarılmasını önlemektedir.

### Performans değerlendirme metrikleri

Veri kümesindeki 2205 örneğin 1221'i kaçak olmayan,
492'si zayıf kaçak ve 492'si şiddetli kaçak sınıfına
aittir. Kaçak olmayan örneklerin toplam veri kümesinin
%55,37'sini oluşturması, genel doğruluk değerinin tek
başına yorumlanmasını sınırlamaktadır.

Bu nedenle model performansı doğruluk, makro kesinlik,
makro duyarlılık, makro F1 ve şiddetli kaçak duyarlılığı
olmak üzere beş metrik üzerinden değerlendirilmektedir.

Her bir sınıf için $TP_i$ doğru pozitif, $FP_i$ yanlış
pozitif ve $FN_i$ yanlış negatif örnek sayısını ifade
etmektedir. Toplam örnek sayısı $N$, sınıf sayısı ise
$K=3$ olarak tanımlanmıştır.

#### Doğruluk (Accuracy)

Doğru sınıflandırılan örneklerin toplam örnek sayısına
oranını göstermektedir.

$$
Accuracy = \frac{\sum_{i=0}^{K-1} TP_i}{N}
$$

#### Makro kesinlik (Macro Precision)

Kesinlik, belirli bir sınıfa ait olduğu tahmin edilen
örneklerin ne kadarının gerçekten o sınıfa ait olduğunu
göstermektedir. Makro kesinlik, sınıf bazında hesaplanan
kesinlik değerlerinin aritmetik ortalamasıdır.

$$
Precision_i = \frac{TP_i}{TP_i + FP_i}
$$

$$
Precision_{macro} =
\frac{1}{K}\sum_{i=0}^{K-1} Precision_i
$$

#### Makro duyarlılık (Macro Recall)

Duyarlılık, bir sınıfa ait gerçek örneklerin ne kadarının
doğru tespit edildiğini göstermektedir. Makro duyarlılık
hesaplanırken her sınıfa eşit ağırlık verilmektedir.

$$
Recall_i = \frac{TP_i}{TP_i + FN_i}
$$

$$
Recall_{macro} =
\frac{1}{K}\sum_{i=0}^{K-1} Recall_i
$$

#### Makro F1 skoru (Macro F1)

F1 skoru, kesinlik ve duyarlılığın harmonik ortalamasıdır.
Her sınıf için ayrı ayrı hesaplanan F1 skorlarının
aritmetik ortalaması alınarak makro F1 skoru elde
edilmektedir.

$$
F1_i =
\frac{2TP_i}{2TP_i + FP_i + FN_i}
$$

$$
F1_{macro} =
\frac{1}{K}\sum_{i=0}^{K-1} F1_i
$$

Makro F1, sınıfların örnek sayılarından bağımsız olarak
her sınıfın performansına eşit ağırlık vermesi nedeniyle
model seçiminde birincil değerlendirme ölçütü olarak
belirlenmiştir.

#### Şiddetli kaçak duyarlılığı (Recall 2)

Şiddetli pompa iç kaçağının tespit edilememesi, bakım
ihtiyacının gözden kaçmasına neden olabileceğinden bu
sınıfın duyarlılığı ayrıca değerlendirilmektedir.

$$
Recall_2 = \frac{TP_2}{TP_2 + FN_2}
$$

Bağımsız test kümesinde 100 şiddetli kaçak örneği
bulunmaktadır. Bu nedenle söz konusu test kümesinde
bir şiddetli kaçak örneğinin yanlış sınıflandırılması,
bu sınıfın duyarlılığında bir yüzde puanlık azalmaya
karşılık gelmektedir.

### SVM ve MLP modelleri

Destek vektör makinesinde (SVM) doğrusal olmayan sınıf sınırlarını temsil etmek için RBF çekirdeği kullanıldı. Düzenleme parametresi C = 1 ve çekirdek katsayısı gamma = scale olarak sabitlendi. Çok katmanlı algılayıcıda (MLP) sırasıyla 64 ve 32 nöron içeren iki gizli katman, ReLU aktivasyonu ve Adam optimizasyonu kullanıldı. En fazla 400 iterasyona izin verildi. Erken durdurma kapatıldı ve rastgelelik tohumu 42 olarak belirlendi.

### Çapraz doğrulama ve model seçimi

Üç özellik seti ile dört modelin 12 kombinasyonu için aynı beş kat kullanıldı. Her kombinasyonun doğrulama tahminlerinden beş metriğin kat ortalaması ve örnek standart sapması hesaplandı. Bağımsız test sonuçları bu hesaplamaya katılmadı. Kayıtlı tahminlerden yeniden hesaplanan beş metrik tüm kombinasyonlarda CV ve test özetleriyle eşleşti.

En yüksek ortalama makro F1 değerini dört kanaldan 29 özellik kullanan C setindeki Random Forest (C–RF) elde etti. Beş katın makro F1 ortalaması %99,40, standart sapması 0,57 yüzde puandı. Şiddetli kaçak duyarlılığı ortalama %99,75 oldu. Model seçimi bağımsız testten önce tamamlandı.

![Makro F1 ortalamaları ve katlar arası standart sapmalar](macro_f1_comparison.png)

![Beş katlı çapraz doğrulama sonuçları](cv_results.png)

### Bağımsız test sonuçları

C–RF, 443 döngünün 440’ını doğru sınıflandırdı. Doğruluk %99,32, makro kesinlik %99,19, makro duyarlılık %99,00, makro F1 %99,10 ve şiddetli kaçak duyarlılığı %98,00 oldu.

Aynı C setinde SVM %95,36 makro F1 ile 99 şiddetli kaçağı, MLP %96,94 makro F1 ile 100 şiddetli kaçağın tümünü doğru sınıflandırdı. MLP bu sınıfta en yüksek duyarlılığa ulaşsa da üç sınıfın birlikte değerlendirildiği makro F1 ölçütünde C–RF daha başarılıydı. Test sonuçları model seçimini veya parametreleri değiştirmek için kullanılmadı.

![Bağımsız testte 12 kombinasyonun performansı](test_results.png)

### Özellik sayısının azaltılması

B setinden C setine geçişte kanal sayısı 17’den 4’e, özellik sayısı 93’ten 29’a düştü. Random Forest için C−B makro F1 farkı doğrulamada +0,28, testte −0,67 yüzde puandı. Şiddetli kaçak duyarlılığındaki farklar sırasıyla +0,28 ve −1,00 yüzde puandı. Dört model, iki aşama ve iki metrik için hesaplanan 16 farkın tamamı −2 yüzde puanlık alt sınırı karşıladı. Bu sonuç, belirlenen toleransın bu veri bölmesinde karşılandığını gösterir. İstatistiksel eşdeğerlik kanıtı sunmaz.

### Karmaşıklık matrisi ve hata analizi

![C–RF bağımsız test sonuçları, satırlarda gerçek ve sütunlarda tahmin edilen sınıflar](confusion_matrix.png)

Kaçak bulunmayan 243 döngünün tümü doğru sınıflandırıldı. Zayıf kaçakların 99’u ve şiddetli kaçakların 98’i doğru tahmin edildi. Hataların bakım açısından farklı sonuçları olabilir.

| Döngü kimliği | Gerçek sınıf | Tahmin | Olası etkisi |
|---|---|---|---|
| 212 | Şiddetli | Kaçak yok | Kaçak tamamen gözden kaçabilir. |
| 213 | Şiddetli | Zayıf | Bakım önceliği düşük belirlenebilir. |
| 395 | Zayıf | Şiddetli | Gereğinden acil müdahale planlanabilir. |

Şiddetli kaçakların birinde model kaçak saptamadı (2→0), birinde ise şiddeti düşük tahmin etti (2→1). İki hata da şiddetli kaçak duyarlılığını birer yüzde puan düşürdü. Özellikle 212 numaralı döngü, genel doğruluğun tek başına bakım açısından önemli hataları gizleyebileceğini gösterdi.

### Deney koşullarına göre hatalar

Soğutucu, valf ve akümülatör değerleri test tahminlerine döngü kimliği üzerinden bağlandı. Bu bilgiler yalnızca hata analizinde kullanıldı. Her döngü üç farklı koşul altında incelendiği için koşulların hata sayıları birbirine eklenmemelidir.

| Koşul | Değer | Test sayısı | Hata | Hata oranı | Şiddetli kaçak | 2→0 | 2→1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Soğutucu (%) | 3 | 311 | 3 | %0,96 | 40 | 1 | 1 |
| Soğutucu (%) | 20 | 82 | 0 | %0,00 | 40 | 0 | 0 |
| Soğutucu (%) | 100 | 50 | 0 | %0,00 | 20 | 0 | 0 |
| Valf (%) | 73 | 30 | 2 | %6,67 | 20 | 1 | 1 |
| Valf (%) | 80 | 90 | 1 | %1,11 | 40 | 0 | 0 |
| Valf (%) | 90 | 30 | 0 | %0,00 | 10 | 0 | 0 |
| Valf (%) | 100 | 293 | 0 | %0,00 | 30 | 0 | 0 |
| Akümülatör (bar) | 90 | 60 | 0 | %0,00 | 10 | 0 | 0 |
| Akümülatör (bar) | 100 | 61 | 0 | %0,00 | 30 | 0 | 0 |
| Akümülatör (bar) | 115 | 51 | 1 | %1,96 | 30 | 0 | 0 |
| Akümülatör (bar) | 130 | 271 | 2 | %0,74 | 30 | 1 | 1 |

Üç hatanın tamamı soğutucu değerinin %3 olduğu 311 döngüde görüldü (3/311, %0,96). Bu koşul test kümesinin büyük bölümünü oluşturduğundan, hataların burada toplanması tek başına soğutucunun etkisini göstermez.

Şiddetli kaçağın yanlış sınıflandırıldığı 212 ve 213 numaralı ardışık döngülerde aynı koşullar kaydedildi. Soğutucu değeri %3, valf değeri %73 ve akümülatör basıncı 130 bardı. Valf değeri %73 olan 30 döngünün 20’sinde şiddetli kaçak vardı. Model bu 20 örneğin 18’ini doğru sınıflandırdı (%90 duyarlılık). Bu alt grupta iki hatanın ardışık döngülerde oluşması, bunların farklı çalışma koşullarına genellenmesini sınırlar.

395 numaralı döngüde soğutucu değeri %3, valf değeri %80 ve akümülatör basıncı 115 bardı. Model bu döngüde zayıf kaçağı şiddetli olarak sınıflandırdı. Valf değeri %80 olan 90 döngüdeki tek hata buydu.

### Sınırlılıklar ve kaynaklar

Bağımsız testte yalnızca üç hata gözlendi. Aynı deney koşulları farklı zamanlarda tekrar edebildiği için sonuçların yeni çalışma koşullarına aktarılabilirliği sınırlıdır. Hata dağılımından nedensel ilişki çıkarılamaz.

- Helwig, N., Pignanelli, E. ve Schütze, A. (2018). *Condition monitoring of hydraulic systems*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems
- HydroSense deney kayıtları. Bölmeler, CV ve test özetleri, model seçim kaydı, set farkları ve döngü bazlı tahminler.
- HydroSense uygulaması. `src/neural.py`, `src/metrics.py`, `src/plots.py`.
