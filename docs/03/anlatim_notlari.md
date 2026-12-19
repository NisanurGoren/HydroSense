# Işıl - anlatım notları

Bu dosya ortak sunumdaki 4. ve 6. slayt içindir. slaytlar.pptx yalnız bu iki içerik slaydını içerir. Nisanur'un ana sunumuna sırasıyla 4. ve 6. konuma aktarılmalıdır. Slaytlarda yerel konuşmacı notları ve kaynaklar da vardır.

## Slayt 4: modeller (yaklaşık 45-60 saniye)

“Bu bölümde aynı döngüleri ve aynı gruplu bölmeleri kullanarak dört farklı modeli karşılaştırdık. RF, 150 karar ağacını birleştiriyor. KNN en yakın beş komşudan yararlanıyor. SVM, RBF çekirdeğiyle karar sınırını öğreniyor. MLP ise 64 ve 32 nöronlu iki gizli katman kullanıyor. KNN, SVM ve MLP'de ölçekleme modelin Pipeline'ı içinde. Böylece ölçekleyici yalnız o turun eğitim verisinden öğreniyor.

Her model için A, B ve C setlerini kullandık. Her yapılandırmada beş CV eğitimi ve bir son eğitim var, toplam 72 eğitim. Birincil modeli test sonucuna göre değil, CV ortalama Macro F1 değerine göre seçtik. Benim görevim RF ve KNN oluşturucuları, ortak eğitim akışı, model seçimi ve sonuçların karşılaştırılmasıydı.”

## Slayt 6: sonuçlar (yaklaşık 60 saniye)

“Tablo dört modelin üç özellik setindeki bütün sonuçlarını gösteriyor. CV'de en yüksek Macro F1 ortalamasını C–RF verdi: yüzde 99,40. Bu nedenle birincil adayımız dört kanallı RF oldu. Ayrı tuttuğumuz 443 döngülük testte Macro F1 yüzde 99,10, şiddetli kaçak Recall yüzde 98. Yani 100 şiddetli kaçak örneğinin 98'ini yakaladı.

B–RF'nin test puanı daha yüksek olsa da test sonuçlarına bakarak seçimi değiştirmedik. Kanal azaltımı için aynı modelde C ile B arasındaki farkı karşılaştırdık. RF'de test Macro F1 farkı eksi 0,67, şiddetli kaçak Recall farkı eksi 1 yüzde puan. İkisi de önceden belirlediğimiz eksi 2 yüzde puan sınırının içinde. Dört modelin CV ve testteki toplam 16 koşulu da sağlandı. Bu, deneyimizde dört kanalın pratik yakınlık eşiğini sağladığını gösteriyor; istatistiksel eşdeğerlik veya farklı makinelere genelleme iddiası değil.”

## Kısa prova yanıtları

- **Neden en yüksek test puanlı B–RF'yi seçmedik?** Testi seçim için kullanırsak bağımsız değerlendirme olmaktan çıkar. Kararı CV aşamasında C–RF olarak kaydettik.
- **Yüzde 98 Recall ne demek?** Gerçek 100 şiddetli kaçaktan 98'i doğru bulundu. Biri kaçak yok, biri zayıf kaçak olarak tahmin edildi.
- **C en iyi dört kanalı mı içeriyor?** Bunu iddia etmiyoruz. C, testten önce seçilmiş fiziksel bir hipotez. Kanal seçimi optimizasyonu yapmadık.
- **B, A'dan her zaman iyi mi?** Hayır. Örneğin KNN'de B'nin CV Macro F1 ortalaması A'dan 3,15 yüzde puan düşük. Eklenen özelliklerin etkisi modele bağlı.
- **Eşik neden 16 koşul?** 4 model × 2 aşama (CV/test) × 2 metrik (Macro F1/şiddetli kaçak Recall). Her modelde dört koşul birlikte sağlanmalı.
- **CV'deki ± güven aralığı mı?** Hayır. Beş katın örnek standart sapması, ddof=1.
- **fit_s enerji mi?** Hayır. Yalnız fit süresi. Enerji ayrı ölçülüyor ve Mert'in bölümünde açıklanıyor.
- **Sızıntıyı nasıl önledik?** Kimlik ve grup ayrıklığı denetleniyor. Test satırları iç eğitime girmiyor. Kimlik, grup, fold ve y özellik matrisine eklenmiyor. Ölçekleyici eğitim bölümünde öğreniliyor.
- **FFT tek başına ne kattı?** Bu deney onu ayırmıyor. B−A, sinyal ve fiziksel özelliklerin birlikte eklenmesinin etkisi.

## Ekip teslimi

Beyza'ya: docs/03/rapor.md ve figures/ altındaki iki şekil.
Nisanur'a: docs/03/slaytlar.pptx ve bu anlatım notları.
Dosyalar depoda paylaşılır; ekip üyelerine otomatik mesaj gönderilmemiştir.
