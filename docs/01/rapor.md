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

HydroSense, pompa iç kaçağını üç düzeyde sınıflandırmayı ve daha az ölçüm kanalıyla çalışmanın sınıflandırma performansına ve hesaplama enerjisine etkisini incelemeyi amaçlar. Bu bölüm, karşılaştırılacak yöntemlerin aynı döngülerle değerlendirilmesini sağlayan veri hazırlama ve doğrulama sürecini kapsar. Sayısal bulgular veri kalitesi ve bölme kayıtlarıyla sınırlıdır.

## 3. Araştırma sorusu

Basınç, debi ve güçten türetilen özellikler temel istatistiksel özelliklere ne ölçüde katkı sağlamaktadır? Yalnızca dört sensör kullanıldığında şiddetli kaçak tespit oranı, Macro F1 ve hesaplama enerjisi nasıl değişmektedir?

| Set | Kanallar ve planlanan içerik | Özellik |
|:---:|:---|---:|
| A | 17 kanalda ortalama, standart sapma, minimum ve maksimum | 68 |
| B | A'ya ek olarak 100 Hz kanallarda RMS, baskın frekans ve entropi ile dört fiziksel özellik | 93 |
| C | B'deki yöntemin PS1, PS2, EPS1 ve FS1 kanallarına uygulanması | 29 |

Fiziksel özellikler motorun döngü enerjisi, akış hacmi, basınç değişimi ve debi değişimidir. Motor enerjisi bir girdi özelliğidir. Algoritmanın hesaplama enerjisi ise ayrı bir değerlendirme ölçütüdür.

B ile A arasındaki fark, ek sinyal özellikleriyle fiziksel özelliklerin **birlikte** katkısını gösterir. Fiziksel özelliklerin tek başına etkisini ayırmak için ek bir kontrollü karşılaştırma gerekir. C ile B karşılaştırması ise aynı özellik tanımları altında kanal azaltımını inceler.

Macro F1, sınıf başına F1 değerlerinin eşit ağırlıklı ortalamasıdır. Şiddetli kaçak duyarlılığı (Recall 2), gerçekte sınıf 2 olan döngüler içinde doğru tespit edilenlerin oranıdır. PRD v1.2'ye göre her iki ölçüt için hem çapraz doğrulamada (CV) hem bağımsız testte şu koşul aranacaktır.

$$
\Delta_{m,d}=m_d(C)-m_d(B)\geq -0{,}02
$$

Burada $m$ ölçütü, $d$ ise değerlendirme aşamasını gösterir. Dört koşulun her biri ayrı ayrı sağlanmalıdır. En fazla iki yüzde puanlık düşüşe izin veren bu karar kuralı, örnekleme belirsizliğini ölçmez ve istatistiksel eşdeğerlik kanıtı sunmaz. Bu bölümde eşiğin sağlanıp sağlanmadığı değerlendirilmemiştir.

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

Kaçak olmayan döngülerin sayısı her bir kaçak sınıfının yaklaşık 2,48 katıdır. İki kaçak düzeyi eşit sıklıkta görülmüştür. Çoğunluk sınıfı genel doğruluk üzerinde daha fazla ağırlığa sahip olduğundan, sınıfları eşit ağırlıklandıran Macro F1 ile şiddetli kaçak duyarlılığının birlikte incelenmesi planlanmıştır.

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

Gerçek test payı %20,09, geliştirme payı %79,91'dir. Test kümesinde 100 şiddetli kaçak döngüsü bulunur. Bu küme ayrılmıştır, ancak model değerlendirmesi henüz yapılmamıştır. Model ve hiperparametre seçimi yalnızca geliştirme verisiyle yapılacaktır.

## 15. Grup bazlı veri sızıntısının önlenmesi

Her iç turda eğitim, doğrulama ve bağımsız test grup kümelerinin ikili kesişimlerinin boş olduğu doğrulanmıştır. Her grup tek bir kat kimliğine sahiptir. Test kimliği $-1$ olan satırlar iç eğitim ve doğrulama indekslerine girmemiştir. Üç sınıf her bölümde temsil edilmektedir.

Ana program, hedef ve bölme sütunlarının özellik tablolarına eklenmesini engeller. Özellikler döngü kimliğiyle bire bir eşleştirilir. Veri üzerinden öğrenilecek dönüşümlerin yalnızca ilgili eğitim bölümünde uyarlanması, sonraki modelleme aşamasında ayrıca denetlenmelidir.

## 16. Tekrarlanabilirlik

Veri hazırlama kayıtları sınıf sayıları, kanal istatistikleri, grup sınırları, döngü bazlı katlar ve kat özetlerini içerir. Bölme üst verisinde profil dosyasının SHA-256 özeti, scikit-learn sürümü, tohum ve dış kat kaydedilmiştir [4]. Grafik betiği sınıf, grup ve kat özetlerini döngü kayıtlarıyla karşılaştırarak şekilleri üretir.

Ana program, CV tamamlandığında her özellik seti için döngü ve sütun sırası standartlaştırılmış sayısal içeriğin SHA-256 özetini kaydedecek şekilde hazırlanmıştır. Bağımsız değerlendirmeden önce bölmeler, seçim kaydı, sütun sırası ve özellik değerleri karşılaştırılacaktır. Bu mekanizma bir deney tasarımı kontrolüdür. Gerçek CV sonucu henüz yoktur.

## 17. Deney ortamı ve yazılım sürümleri

Windows ortamında proje içindeki Python 3.12.16 sanal ortamı kullanılmıştır. Aşağıdaki sürümler proje bağımlılık dosyasında sabitlenmiştir. Bölme kaydındaki scikit-learn sürümü bu dosyayla uyumludur.

| Paket | Sürüm | Paket | Sürüm |
|:---|:---|:---|:---|
| NumPy | 2.5.5 | pandas | 3.1.2 |
| SciPy | 1.18.1 | scikit-learn | 1.10.0 |
| Matplotlib | 3.11.2 | pytest | 9.2.0 |
| CodeCarbon | 3.3.3 | | |

CodeCarbon'ın bağımlılıklar arasında bulunması enerji veya karbon emisyonu ölçümünün gerçekleştirildiği anlamına gelmez.

## 18. Yöntemin sınırlılıkları

- Aynı deney koşulu daha sonra başka bir grupta yeniden görülebilir. Grup ayrıklığı, tüm koşulların veya zaman bağımlılıklarının ayrıldığı anlamına gelmez.
- Veri tek deney düzeneğinden elde edilmiştir. Farklı pompalar ve işletme koşullarına genelleme bu bölmeyle doğrulanamaz.
- IQR analizi çalışma evrelerini ayrı ayrı modellemez. Sınır dışındaki ölçümlerin fiziksel nedeni bu analizden çıkarılamaz.
- Kanal sayısındaki azalma tek başına hesaplama enerjisindeki değişimi göstermez. Enerji ve emisyon için ayrıca ölçüm gerekir.

## 19. Ekip görev dağılımı

Beyza Ayan (01) veri kalitesi, veri sözlüğü, doğrulama bölmeleri, ana program entegrasyonu, ilgili otomatik testler ve bu bölümün şekillerinden sorumludur. Eğitim, model seçimi ve sonuçların özetlenmesi Işıl'ın görev alanındadır. Özellik çıkarımı, model uygulamaları, enerji ölçümü ve performans görselleştirmeleri ilgili ekip üyelerinin bölümlerinde ele alınacaktır.

## 20. Kaynakça

[1] UCI Machine Learning Repository (2018). [Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems). DOI [10.24432/C5CW21](https://doi.org/10.24432/C5CW21).

[2] ZeMA gGmbH (2018). *Condition monitoring of hydraulic systems*. Veri setiyle dağıtılan description.txt ve documentation.txt dosyaları. [UCI veri arşivi](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip).

[3] scikit-learn geliştiricileri. [StratifiedGroupKFold API belgesi](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).

[4] HydroSense proje kayıtları. PRD v1.2 veri hazırlama ve değerlendirme gereksinimleri, docs/01/veri_sozlugu.md, src/data.py, src/main.py ve requirements.txt. Yerel analiz kaynakları artifacts/ dizinindeki classes.csv, data_quality.csv, groups.csv, splits.csv, fold_summary.csv ve split_metadata.json dosyalarıdır.
