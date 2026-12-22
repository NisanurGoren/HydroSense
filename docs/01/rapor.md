---
title: "HydroSense — Hidrolik pompa iç kaçağının sınıflandırılması"
subtitle: "Veri hazırlama ve grup bazlı doğrulama"
author: "Beyza Ayan (01)"
lang: tr-TR
papersize: a4
geometry: margin=23mm
fontsize: 11pt
---

## 1. Problem tanımı

Hidrolik pompadaki iç kaçağın şiddetini belirlemek için her yük döngüsünde kaydedilen çok kanallı ölçümlerden yararlanılabilir. Aynı deneyde soğutucu, valf ve akümülatör koşulları da değiştiğinden, pompa durumuna özgü örüntüleri diğer bileşenlerin etkilerinden ayırmak gerekir. Ayrıca art arda tekrarlanan koşulların eğitim ve değerlendirme kümelerine dağılması, modelin yeni bir deney dizisindeki başarısı hakkında yanıltıcı bir izlenim verebilir.

## 2. Projenin amacı

HydroSense, pompa iç kaçağını üç düzeyde sınıflandırmayı ve kanal sayısının azaltılmasının performans ile hesaplama enerjisine etkisini incelemeyi amaçlar. Bu bölüm veri hazırlama, grup bazlı doğrulama ve ekip modüllerinin entegrasyonunu ele alır. Sonuçlar, kayıtlı tahminler ve enerji ölçümleri üzerinden değerlendirilmiştir [4, 5].

## 3. Araştırma sorusu

Basınç, debi ve güçten türetilen özellikler temel istatistiksel özelliklere ne ölçüde katkı sağlamaktadır? Yalnızca dört sensör kullanıldığında şiddetli kaçak tespit oranı, Macro F1 ve hesaplama enerjisi nasıl değişmektedir?

| Set | Kanallar ve özellikler | Özellik |
|:---:|:---|---:|
| A | 17 kanalda ortalama, standart sapma, minimum ve maksimum | 68 |
| B | A'ya ek olarak 100 Hz kanallarda RMS, baskın frekans ve entropi ile dört fiziksel özellik | 93 |
| C | B'deki yöntemin PS1, PS2, EPS1 ve FS1 kanallarına uygulanması | 29 |

Fiziksel özellikler motorun döngü enerjisi, akış hacmi, basınç değişimi ve debi değişimidir. Motor enerjisi bir girdi özelliğidir. Algoritmanın hesaplama enerjisi ise ayrı bir değerlendirme ölçütüdür.

B ile A arasındaki fark, ek sinyal özellikleriyle fiziksel özelliklerin **birlikte** katkısını gösterir. Fiziksel özelliklerin tek başına etkisini ayırmak için ek bir kontrollü karşılaştırma gerekir. C ile B karşılaştırması ise aynı özellik tanımları altında kanal azaltımını inceler.

Macro F1, sınıf başına F1 değerlerinin eşit ağırlıklı ortalamasıdır. Şiddetli kaçak duyarlılığı (Recall 2), gerçek sınıfı 2 olan döngüler içinde doğru tespit edilenlerin oranıdır. PRD v1.2 uyarınca her iki ölçüt için hem çapraz doğrulamada (CV) hem bağımsız testte aşağıdaki koşul sınanmıştır.

$$
\Delta_{m,d}=m_d(C)-m_d(B)\geq -0{,}02
$$

Burada $m$ ölçütü, $d$ değerlendirme aşamasını gösterir. Her model için dört koşul ayrı ayrı değerlendirilmiştir. En fazla iki yüzde puanlık düşüşe izin veren bu kural, örnekleme belirsizliğini ölçmez ve istatistiksel eşdeğerlik kanıtı sunmaz.

## 4. Veri setinin tanıtılması

UCI *Condition Monitoring of Hydraulic Systems* veri seti, bir yağ tankı üzerinden bağlanan çalışma ve soğutma-filtreleme devrelerine sahip deney düzeneğinden elde edilmiştir [1, 2]. Her biri 60 saniye süren 2.205 yük döngüsü kaydedilmiştir.

Her kanalın dosyasında satırlar döngüleri, sütunlar ise döngü içindeki örnekleme anlarını gösterir. Döngü başına $7\times6000+2\times600+8\times60=43\,680$ ölçüm vardır. Böylece **96.314.400 sensör ölçümü, 2.205 ayrı satır gözlemi** halinde temsil edilir. Öğrenme birimi bir tam döngüdür. Zaman noktaları ayrı eğitim örneklerine dönüştürülmemiştir. Satırların ayrı gözlem birimleri olması, ardışık döngülerin istatistiksel olarak bağımsız olduğunu garanti etmez.

## 5. Sensörler ve örnekleme frekansları

**Tablo 1.** Kanal başına ölçüm düzeni. Son sütun tek kanalda bir döngüde kaydedilen değer sayısıdır [2].

| Kanal | Büyüklük | Birim | Hz | Ölçüm |
|:---|:---|:---|---:|---:|
| PS1–PS6 | Basınç | bar | 100 | 6.000 |
| EPS1 | Motor gücü | W | 100 | 6.000 |
| FS1–FS2 | Hacimsel debi | L/dk | 10 | 600 |
| TS1–TS4 | Sıcaklık | °C | 1 | 60 |
| VS1 | Titreşim | mm/s | 1 | 60 |
| CE | Soğutma verimi | % | 1 | 60 |
| CP | Soğutma gücü | kW | 1 | 60 |
| SE | Verim faktörü | % | 1 | 60 |

Resmî dokümanlar CE ve CP'yi sanal sensör olarak tanımlar. Dolayısıyla 17 sayısı ölçüm kanallarını ifade eder. Farklı frekanslardaki kanallar kendi zaman çözünürlüklerinde korunmuştur.

## 6. Hedef değişkenin belirlenmesi

Her döngü için profil dosyası sırasıyla soğutucu durumu, valf durumu, pompa iç kaçağı, akümülatör basıncı ve kararlılık bayrağı içerir. Hedef yalnızca üçüncü sütundan, Python gösterimiyle `profile[:, 2]`, alınmıştır. Etiketler tamsayıya dönüştürülmeden önce geçerli değer kümesine üyelikleri denetlenmiştir. Kararlılık bayrağına göre döngü elenmemiştir.

## 7. Sınıf dağılımı ve sınıf dengesizliği

**Tablo 2.** Profil dosyasındaki hedef dağılımı. Yüzdeler iki ondalığa yuvarlanmıştır.

| Kod | Pompa durumu | Döngü | Pay |
|---:|:---|---:|---:|
| 0 | Kaçak yok | 1.221 | %55,37 |
| 1 | Zayıf kaçak | 492 | %22,31 |
| 2 | Şiddetli kaçak | 492 | %22,31 |
| | **Toplam** | **2.205** | **%100** |

![Şekil 1. Pompa iç kaçağı sınıflarının döngü sayıları ve toplam içindeki payları.](sinif_dagilimi.png){width=95%}

Kaçak olmayan döngülerin sayısı her bir kaçak sınıfının yaklaşık 2,48 katıdır. Çoğunluk sınıfının genel doğruluk üzerindeki ağırlığı nedeniyle, sınıflara eşit ağırlık veren Macro F1 ile şiddetli kaçak duyarlılığı birlikte incelenmiştir.

## 8. Veri ön işleme

Başlıksız, sekmeyle ayrılmış dosyalar özgün sırada okunmuştur. Bellek kullanımını sınırlamak için kanallar tek tek işlenmiştir. Her döngüye sıfırdan başlayan ve 2.204'e kadar ilerleyen bir `cycle_id` atanmıştır. Bu anahtar, farklı kanalların ve profil etiketlerinin aynı döngüde eşleştirilmesini sağlar.

Beş profil alanında 180 benzersiz kombinasyon bulunmuş, 156 kombinasyon birden fazla kez gözlenmiştir. İlk görünümden sonraki 2.025 satır korunmuştur. Aynı koşulda yapılan farklı ölçümlerin eşit olması gerekmez. Veri hazırlama sırasında filtreleme, normalizasyon, yeniden örnekleme veya yapay sınıf dengeleme uygulanmamıştır.

## 9. Eksik ve sonsuz değer kontrolleri

Profil matrisi 2.205 satır ve 5 sütundan oluşmaktadır. Profilde eksik değer, sonsuz değer veya geçersiz hedef etiketi bulunmamıştır. On yedi kanalın her biri Tablo 1'deki beklenen sütun sayısına ve 2.205 satıra sahiptir. Ölçüm matrislerinin tamamında eksik ve sonsuz değer sayıları sıfırdır. Bu kontroller geçersiz veriyle işlem yapılmasını durdurur. Sensör kalibrasyonunun doğruluğunu tek başına göstermez.

## 10. IQR yöntemiyle uç değer analizi

Her kanal için tüm döngülerdeki ölçümler birlikte ele alınmıştır. $Q_1$ ve $Q_3$ sırasıyla 25. ve 75. yüzdeliklerdir. Çeyrekler açıklığı (IQR), dağılımın ortadaki yarısının genişliğini ölçer.

$$
\mathrm{IQR}=Q_3-Q_1
$$

$$
L=Q_1-1{,}5\,\mathrm{IQR},\qquad
U=Q_3+1{,}5\,\mathrm{IQR}
$$

$N$ kanaldaki toplam ölçüm sayısı olmak üzere, sınır dışındaki ölçümlerin yüzde oranı aşağıdaki gibi hesaplanmıştır. Gösterge fonksiyonu $\mathbf{1}$ yalnızca koşul sağlandığında bir değerini alır.

$$
p=\frac{100}{N}\sum_{i=1}^{N}\mathbf{1}\{x_i<L\ \lor\ x_i>U\}
$$

Örneğin PS1 için $Q_1=148{,}91$ bar ve $Q_3=165{,}56$ bar olduğundan IQR 16,65 bar, alt sınır 123,935 bar ve üst sınır 190,535 bardır. Bu aralığın dışında 1.131.463 ölçüm (%8,55) bulunmuştur.

![Şekil 2. Her kanalda kendi IQR sınırlarının dışında kalan ölçümlerin oranı.](iqr_analizi.png){width=95%}

En yüksek oran FS1'de (%25,24) gözlenmiştir. PS3 (%23,52) ve PS4 (%23,44) benzer oranlar göstermiştir. Yedi kanalda sınır dışı ölçüm vardır. Payda her kanalın kendi ölçüm sayısıdır. Bu oranlar arızalı döngü yüzdesi olarak yorumlanamaz.

## 11. Uç değerlerin korunma gerekçesi

Bir yük döngüsü boyunca çalışma evreleri değişebilir. Bu nedenle kanal geneline göre sıra dışı olan bir değer, belirli bir evrede beklenen bir geçişi veya bir arıza belirtisini temsil edebilir. Ölçüm hatasını doğrulayan bağımsız kanıt bulunmadığından sınır dışındaki değerler silinmemiş veya baskılanmamıştır. Tüm veri üzerinde hesaplanan IQR sınırları yalnızca betimsel incelemede kullanılmıştır. Model için bir dönüşüm veya karar eşiği olarak kullanılmamıştır.

## 12. Ardışık deney gruplarının oluşturulması

İlk dört profil alanının oluşturduğu koşul vektörü $c_i$ ile gösterilsin. İlk grup $g_0=0$ olarak tanımlanır. Sonraki döngülerde grup kimliği şu kuralla güncellenir.

$$
g_i=g_{i-1}+\mathbf{1}\{c_i\ne c_{i-1}\}
$$

Kararlılık bayrağının tek başına değişmesi yeni grup başlatmaz. Örneğin A, A, A, B, B, A, A dizisinin grup kimlikleri 0, 0, 0, 1, 1, 2, 2 olur. Daha önce gözlenen koşula geri dönüldüğünde yeni bir deney dizisi başlar.

![Şekil 3. Döngü sayısına göre ardışık deney gruplarının frekansı.](grup_buyuklukleri.png){width=95%}

Toplam 194 grubun 154'ü 10 döngüden oluşur. Grup büyüklükleri 1 ile 210 arasında değişmektedir. Medyan 10, ortalama 11,37 döngüdür. İki grubun 200, bir grubun 210 döngü içermesi nedeniyle eşit sayıda grup ayırmak, eşit sayıda örnek ayırmayı garanti etmez.

## 13. StratifiedGroupKFold doğrulama protokolü

Dış ve iç bölmelerde scikit-learn kütüphanesinin StratifiedGroupKFold yöntemi kullanılmıştır [3]. Bu yöntem grupları bütün tutarken sınıf oranlarını olabildiğince korumayı hedefler. Her iki aşamada kat sayısı 5, karıştırma açık ve rastgelelik tohumu 42'dir. Sıfır tabanlı dış kat 0, tüm kontrolleri geçen ilk aday olmuştur. Alternatif tohum veya sabit blok kullanılmamıştır.

Dış test ayrıldıktan sonra geliştirme döngüleri beş iç kata bölünmüştür. Göreli indeksler özgün döngü kimliklerine geri taşınmıştır. Her turda bir kat doğrulamaya, kalan dört kat eğitime ayrılır.

**Tablo 3.** İç doğrulama kümelerinde sınıf sayıları ve kat içindeki yüzdeler. Her hücrede önce döngü sayısı verilmiştir.

| Kat | Grup | Sınıf 0 | Sınıf 1 | Sınıf 2 | Toplam |
|---:|---:|---:|---:|---:|---:|
| 0 | 22 | 200 (%56,18) | 76 (%21,35) | 80 (%22,47) | 356 |
| 1 | 27 | 200 (%56,82) | 76 (%21,59) | 76 (%21,59) | 352 |
| 2 | 38 | 193 (%54,67) | 80 (%22,66) | 80 (%22,66) | 353 |
| 3 | 37 | 192 (%54,55) | 80 (%22,73) | 80 (%22,73) | 352 |
| 4 | 43 | 193 (%55,30) | 80 (%22,92) | 76 (%21,78) | 349 |

![Şekil 4. Doğrulama katlarındaki üç sınıfın oransal dağılımı.](fold_dagilimi.png){width=100%}

Her doğrulama katında 76 veya 80 şiddetli kaçak döngüsü vardır. Grup sayıları 22 ile 43 arasında değişirken, doğrulama kümesi büyüklükleri 349 ile 356 döngü arasında kalmıştır. Her geliştirme döngüsü tam bir kez doğrulamada yer almıştır.

## 14. Bağımsız test kümesinin ayrılması

Dış bölmede 27 gruptan oluşan 443 döngü bağımsız test için ayrılmıştır. Kalan 167 gruptaki 1.762 döngü geliştirme kümesini oluşturmuştur.

**Tablo 4.** Dış bölmelerde sınıf sayıları ve bölüm içindeki payları.

| Bölüm | Sınıf 0 | Sınıf 1 | Sınıf 2 | Toplam |
|:---|---:|---:|---:|---:|
| Geliştirme | 978 (%55,51) | 392 (%22,25) | 392 (%22,25) | 1.762 |
| Test | 243 (%54,85) | 100 (%22,57) | 100 (%22,57) | 443 |

![Şekil 5. Geliştirme ve bağımsız test kümelerinin tüm döngüler içindeki payı.](veri_bolmeleri.png){width=95%}

Test payı %20,09, geliştirme payı %79,91'dir. CV sırasında 1.762 geliştirme döngüsü kullanılmıştır. Her yapılandırma için 443 bağımsız test döngüsü bir kez değerlendirilmiştir. Test sonuçları model seçiminde kullanılmamıştır.

## 15. Grup bazlı veri sızıntısının önlenmesi

Her iç turda eğitim, doğrulama ve bağımsız test grup kümelerinin ikili kesişimlerinin boş olduğu doğrulanmıştır. Her grup tek bir kat kimliğine sahiptir. Test kimliği $-1$ olan satırlar iç eğitim ve doğrulama indekslerine girmemiştir. Üç sınıf her bölümde temsil edilmektedir.

Ana program hedef ve bölme sütunlarını özellik tablosundan dışlar. A, B ve C tablolarının her biri 2.205 benzersiz döngü kimliğiyle bire bir eşleştirilmiştir. A'nın 68 ve C'nin 29 özelliği, B'deki karşılıklarıyla tüm döngülerde aynı değerleri vermiştir. Kayıtlı 21.144 CV tahmininde bağımsız test döngüsü bulunmamıştır. Her test tahmin dosyasındaki kimlikler, gerçek etiketler ve katlar bölme kayıtlarıyla eşleşmiştir.

## 16. Tekrarlanabilirlik

Veri hazırlama kayıtları sınıf sayıları, kanal istatistikleri, grup sınırları, döngü bazlı katlar ve kat özetlerini içerir. Bölme üst verisinde profil dosyasının SHA-256 özeti, scikit-learn sürümü, tohum ve dış kat kaydedilmiştir [4]. Grafik betiği sınıf, grup ve kat özetlerini döngü kayıtlarıyla karşılaştırarak şekilleri üretir.

CV sözleşmesindeki bölme ve seçim özetleri, üç özellik tablosunun sütunları ve sayısal SHA-256 özetleri ile 25 CV sonuç dosyasının özetleri doğrulanmıştır. 60 CV katı ve 12 test değerlendirmesinde tahminlerden yeniden hesaplanan doğruluk, makro kesinlik, makro duyarlılık, Macro F1 ve Recall 2 değerleri kayıtlarla eşleşmiştir. Sonuç arşivindeki 64 dosyanın tamamı yerel çıktılarla aynı SHA-256 özetine sahiptir [5].

Deney öncesi ortam kayıtları `develop` dalında `3571d55` sürümünü göstermektedir. CV sözleşmesi doğrudan commit kimliği içermediği için sonuçların üretildiği sürüm kesin olarak doğrulanamamaktadır.

## 17. Deney ortamı ve yazılım sürümleri

Windows ortamında proje içindeki Python 3.12.16 sanal ortamı kullanılmıştır. Aşağıdaki sürümler proje bağımlılık dosyasında sabitlenmiştir. Bölme kaydındaki scikit-learn sürümü bu dosyayla uyumludur.

| Paket | Sürüm | Paket | Sürüm |
|:---|:---|:---|:---|
| NumPy | 2.5.5 | pandas | 3.1.2 |
| SciPy | 1.18.1 | scikit-learn | 1.10.0 |
| Matplotlib | 3.11.2 | pytest | 9.2.0 |
| CodeCarbon | 3.3.3 | | |

Deney öncesi ortam kaydında Intel Core i5-12500H işlemci (12 fiziksel çekirdek, 16 mantıksal işlemci) ve yaklaşık 16 GB bellek bildirilmiştir. Enerji ölçümlerinde CodeCarbon kullanılmıştır. Ölçüm koşulları ve süre sınırlılıkları aşağıda açıklanmıştır.

### 17.1. CV sonuçları ve birincil aday

**Tablo 5.** Beş doğrulama katının ortalaması ± örnek standart sapması (ddof = 1). Seçim yuvarlanmamış değerler üzerinden yapılmıştır.

| Set | Model | Macro F1 | Recall 2 |
|:---:|:---|---:|---:|
| A | RF | 0,9860 ± 0,0093 | 0,9793 ± 0,0273 |
| A | KNN | 0,8638 ± 0,0274 | 0,8158 ± 0,0706 |
| A | SVM | 0,9481 ± 0,0164 | 0,9161 ± 0,0525 |
| A | MLP | 0,9820 ± 0,0085 | 0,9672 ± 0,0224 |
| B | RF | 0,9912 ± 0,0096 | 0,9947 ± 0,0118 |
| B | KNN | 0,8324 ± 0,0463 | 0,7550 ± 0,1098 |
| B | SVM | 0,9481 ± 0,0164 | 0,9212 ± 0,0506 |
| B | MLP | 0,9881 ± 0,0077 | 0,9874 ± 0,0088 |
| C | RF | 0,9940 ± 0,0057 | 0,9975 ± 0,0056 |
| C | KNN | 0,8850 ± 0,0627 | 0,8671 ± 0,0349 |
| C | SVM | 0,9761 ± 0,0223 | 0,9850 ± 0,0271 |
| C | MLP | 0,9912 ± 0,0087 | 0,9924 ± 0,0113 |

Öncelik en yüksek ortalama Macro F1 değerine verilmiştir. Eşitlik halinde sırasıyla yüksek Recall 2, az kanal sayısı, ardından alfabetik set ve model adı esas alınmıştır. C setindeki rastgele orman (RF) ilk ölçütte en yüksek değeri almıştır. Seçim kaydındaki birincil aday C-RF ile bağımsız sıralama uyuşmaktadır.

### 17.2. Bağımsız test ve hata analizi

**Tablo 6.** Her yapılandırma için aynı 443 döngüde hesaplanan test sonuçları.

| Set | Model | Doğruluk | Macro F1 | Recall 2 |
|:---:|:---|---:|---:|---:|
| A | RF | 0,9955 | 0,9933 | 0,9900 |
| A | KNN | 0,8826 | 0,8404 | 0,7800 |
| A | SVM | 0,9549 | 0,9364 | 0,8800 |
| A | MLP | 0,9526 | 0,9499 | 0,9900 |
| B | RF | 0,9977 | 0,9976 | 0,9900 |
| B | KNN | 0,8804 | 0,8362 | 0,8200 |
| B | SVM | 0,9639 | 0,9520 | 0,9500 |
| B | MLP | 0,9526 | 0,9511 | 0,9900 |
| C | RF | 0,9932 | 0,9910 | 0,9800 |
| C | KNN | 0,8804 | 0,8447 | 0,8300 |
| C | SVM | 0,9571 | 0,9536 | 0,9900 |
| C | MLP | 0,9707 | 0,9694 | 1,0000 |

B-RF bağımsız testte en yüksek Macro F1 değerini elde etmiştir. Test öncesinde seçilen C-RF birincil aday olarak korunmuştur.

**Tablo 7.** C-RF karışıklık matrisi. Satırlar gerçek sınıfları, sütunlar tahminleri göstermektedir.

| Gerçek sınıf | Kaçak yok | Zayıf | Şiddetli | Toplam |
|:---|---:|---:|---:|---:|
| Kaçak yok | 243 | 0 | 0 | 243 |
| Zayıf kaçak | 0 | 99 | 1 | 100 |
| Şiddetli kaçak | 1 | 1 | 98 | 100 |

C-RF, 443 döngünün 440'ını doğru sınıflandırmıştır. Şiddetli kaçakların biri zayıf kaçak, biri kaçak yok olarak tahmin edilmiştir. İkinci hata, şiddetli bir arızanın tamamen gözden kaçması açısından önemlidir.

### 17.3. Araştırma sorusunun değerlendirilmesi

B−A farkı bağımsız test Macro F1 değerinde RF için +0,004307, KNN için −0,004277 olmuştur. Ek özelliklerin katkısı modele göre değişmiştir. Fiziksel özelliklerin tek başına katkısı bu tasarımla ayrıştırılamaz.

B'den C'ye geçişte kanal sayısı 17'den 4'e düşmüştür (%76,47 azalma). RF için C−B farkı CV'de Macro F1 için +0,002835 ve Recall 2 için +0,002763'tür. Bağımsız testte aynı farklar sırasıyla −0,006683 ve −0,010000 olmuştur. Dört modelin her biri iki aşamada da iki ölçüt için −0,02 eşiğini sağlamıştır. Bu nedenle PRD'nin pratik karar kuralına göre C ve B performansları yakındır [5].

### 17.4. Hesaplama enerjisi ve ölçüm süresi

Üç özellik çıkarma işi ve 12 model eğitimi için üçer ölçüm kaydedilmiştir. Her işin üç ölçümünde tekrar sayısı sabit tutulmuştur. Toplam kWh tekrar sayısına bölünmüş, ardından üç ölçümün medyanı ve aralığı hesaplanmıştır. Tabloda okunabilirlik için kWh değerleri bir milyonla çarpılarak mWh birimine çevrilmiştir.

**Tablo 8.** Tam ve azaltılmış setlerde çalıştırma başına hesaplama enerjisi (mWh).

| İş | Set | Medyan | En küçük–en büyük |
|:---|:---:|---:|---:|
| Özellik çıkarma | B | 135,861 | 124,323–142,910 |
| Özellik çıkarma | C | 65,431 | 65,258–68,040 |
| RF eğitimi | B | 4,117 | 4,114–4,142 |
| RF eğitimi | C | 2,801 | 2,746–2,812 |

B'ye göre C'nin medyan özellik çıkarma enerjisi %51,84, medyan RF eğitim enerjisi %31,97 daha düşüktür. Bu karşılaştırma iki işi ayrı değerlendirir. Emisyon sütunu, proje kodundaki ETKB 2023 katsayısıyla (469 g CO₂e/kWh) hesaplanan tahmini değerleri içerir [5].

45 kaydın tümü geçerli sayısal değerler içermektedir. Bununla birlikte, KNN eğitimine ait dokuz ölçümün tamamı 15 saniyelik sürenin altında kalmıştır. A setinde 4.937 tekrar 10,56–10,81 saniye, B'de 3.704 tekrar 14,32–14,47 saniye, C'de 7.512 tekrar 10,03–10,24 saniye sürmüştür. Tek ısınma turuyla belirlenen tekrar sayısı hedef süreyi garanti etmemiştir. Bu kayıtlar korunmuş ve süre sapması KNN enerji karşılaştırmasının sınırlılığı olarak değerlendirilmiştir.

## 18. Yöntemin sınırlılıkları

- Aynı deney koşulu daha sonra başka bir grupta yeniden görülebilir. Grup ayrıklığı, tüm koşulların veya zaman bağımlılıklarının ayrıldığı anlamına gelmez.
- Veri tek deney düzeneğinden elde edilmiştir. Farklı pompalar ve işletme koşullarına genelleme bu bölmeyle doğrulanamaz.
- IQR analizi çalışma evrelerini ayrı ayrı modellemez. Sınır dışındaki ölçümlerin fiziksel nedeni bu analizden çıkarılamaz.
- Özellik çıkarma ölçümü dosya okumayı da kapsar. C setinde daha az dosya okunması farkın bir kısmını açıklayabilir. Tahmin enerjisi ölçülmemiştir. Üçer ölçümden elde edilen sonuçlar kullanılan donanım ve çalışma koşullarıyla sınırlıdır.
- Sabit 60 saniyelik döngülerde hacim ile ortalama debi sayısal olarak eşittir. Motor enerjisi de ortalama gücün sabit katıdır. Bu bağımlılıklar özellikle KNN'de aynı bilginin birden fazla kez ağırlıklandırılmasına yol açabilir.

## 19. Ekip görev dağılımı

| Sorumlu | PRD v1.2 görev alanı |
|:---|:---|
| Beyza Ayan (01) | Veri sözlüğü, veri kalitesi, bölmeler, ana program, entegrasyon testleri, çıktı denetimi, kod paketi, ortak rapor ve 1. ve 10. slaytlar |
| Elif (02) | Sinyal özellikleri, birleştirme ve fiziksel yorum |
| Işıl (03) | Modeller, eğitim, seçim ve karşılaştırma tabloları |
| Nisanur (04) | Metrikler, hata analizi, görselleştirme ve ortak sunum |
| Mert (05) | Fiziksel özellikler, enerji ve karbon hesapları |

## 20. Kaynakça

[1] UCI Machine Learning Repository (2018). [Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems). DOI [10.24432/C5CW21](https://doi.org/10.24432/C5CW21).

[2] ZeMA gGmbH (2018). *Condition monitoring of hydraulic systems*. Veri setiyle dağıtılan description.txt ve documentation.txt dosyaları. [UCI veri arşivi](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip).

[3] scikit-learn geliştiricileri. [StratifiedGroupKFold API belgesi](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).

[4] HydroSense proje kayıtları. Ortak PRD v1.2 ve Beyza Ayan kişisel PRD v1.2, docs/01/veri_sozlugu.md, src/data.py, src/main.py ve requirements.txt. Veri kayıtları classes.csv, data_quality.csv, groups.csv, splits.csv, fold_summary.csv ve split_metadata.json dosyalarıdır.

[5] HydroSense deney arşivi (Aralık 2026). HydroSense_deney_sonuclari.zip içindeki cv_contract.json, selection.json, cv_summary.csv, test_summary.csv, set_deltas.csv, energy.csv, runs/ ve predictions/ kayıtları. Ortam ve hesaplama yöntemi için yerel ortam_01_20261219_133502_600639.json ve src/energy.py kullanılmıştır.
