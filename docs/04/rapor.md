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

### Metriklerin hesaplanması ve raporlanması

Tüm performans metrikleri 0 ile 1 arasında hesaplanmaktadır.
Sınıf sıralaması kaçak yok (0), zayıf kaçak (1) ve
şiddetli kaçak (2) olarak sabit tutulmuştur. Paydanın
sıfır olduğu durumlarda ilgili metrik değeri sıfır
olarak kabul edilmektedir.

Çapraz doğrulama sonuçları beş katın aritmetik ortalaması
ve örnek standart sapması ile raporlanacaktır.

$$
\bar{x} = \frac{1}{k}\sum_{j=1}^{k} x_j
$$

$$
s = \sqrt{\frac{\sum_{j=1}^{k}(x_j-\bar{x})^2}{k-1}}
$$

Burada $k=5$ doğrulama katı sayısını, $x_j$ ise ilgili
katta elde edilen performans değerini ifade etmektedir.
Standart sapma, model performansının farklı veri
bölmelerindeki değişkenliğini değerlendirmek amacıyla
kullanılmaktadır.

Bağımsız test sonuçları çapraz doğrulama sonuçlarından
ayrı raporlanacaktır. Hesaplama ve model seçiminde
yuvarlanmamış değerler kullanılacak, yuvarlama yalnızca
sonuçların gösterimi sırasında uygulanacaktır.
