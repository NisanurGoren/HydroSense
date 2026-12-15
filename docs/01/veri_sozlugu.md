# HydroSense veri sözlüğü

[UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) · [DOI 10.24432/C5CW21](https://doi.org/10.24432/C5CW21)

Hidrolik deney düzeneğinde dört bileşenin durumu değiştirilerek çok kanallı ölçümlerle arıza şiddetinin belirlenmesi amaçlanır. HydroSense pompa iç kaçağını sınıflandırır. Her satır 60 saniyelik bir yük döngüsüdür. 2205 döngünün her birinde 43 680 ölçüm vardır. Başlıksız TXT dosyalarında alanlar sekmeyle ayrılır. Tüm dosyalar aynı satır sırasını kullanır. Zaman noktaları ayrı örnek sayılmaz.

## Kanallar

Birimler ve kanal tanımları veriyle gelen `description.txt` ve `documentation.txt` dosyalarına dayanır. Bu belgeler CE ve CP kanallarını sanal sensör olarak belirtir.

| Kanal | Ölçüm | Birim | Hz | Ölçüm/döngü |
|---|---|---|---:|---:|
| PS1 | Basınç | bar | 100 | 6000 |
| PS2 | Basınç | bar | 100 | 6000 |
| PS3 | Basınç | bar | 100 | 6000 |
| PS4 | Basınç | bar | 100 | 6000 |
| PS5 | Basınç | bar | 100 | 6000 |
| PS6 | Basınç | bar | 100 | 6000 |
| EPS1 | Motor gücü | W | 100 | 6000 |
| FS1 | Hacimsel debi | L/dk | 10 | 600 |
| FS2 | Hacimsel debi | L/dk | 10 | 600 |
| TS1 | Sıcaklık | °C | 1 | 60 |
| TS2 | Sıcaklık | °C | 1 | 60 |
| TS3 | Sıcaklık | °C | 1 | 60 |
| TS4 | Sıcaklık | °C | 1 | 60 |
| VS1 | Titreşim | mm/s | 1 | 60 |
| CE | Soğutma verimi (sanal) | % | 1 | 60 |
| CP | Soğutma gücü (sanal) | kW | 1 | 60 |
| SE | Verim faktörü | % | 1 | 60 |

## profile.txt

| İndeks | Alan | Değerlerin anlamı |
|---:|---|---|
| 0 | Soğutucu durumu (%) | 3 arızaya yakın, 20 düşük verim, 100 tam verim |
| 1 | Valf durumu (%) | 100 ideal, 90 hafif gecikme, 80 ciddi gecikme, 73 arızaya yakın |
| 2 | Pompa iç kaçağı (y) | 0 kaçak yok, 1 zayıf kaçak, 2 şiddetli kaçak |
| 3 | Hidrolik akümülatör (bar) | 130 ideal, 115 hafif düşük, 100 ciddi düşük, 90 arızaya yakın |
| 4 | Kararlılık bayrağı | 0 kararlı, 1 kararlı duruma henüz ulaşılmamış olabilir |

Yalnızca sütun 2 hedef değişkendir. Tekrarlanan profiller farklı döngülere aittir ve korunur.

## splits.csv ve sızıntı kontrolleri

- `cycle_id` ham dosyalardaki sıfır tabanlı satır indeksidir (0–2204).
- `y` doğrulanmış tamsayı kaçak sınıfıdır.
- `group` sıfırdan başlar. İlk dört koşuldan biri değiştiğinde bir artar. Kararlılık değişimi grubu bölmez. Eski koşula dönüş yeni bir grup başlatır.
- `fold` bağımsız test için −1, geliştirme için 0–4 değerini alır. Tur k için doğrulama katı k, eğitim ise kalan dört geliştirme katıdır.

Dış ve iç bölmelerde beş katlı StratifiedGroupKFold kullanılır. Karıştırma açıktır. 42 ile başlanır, geçerli ilk dış ve iç kombinasyon seçilir. Gerekirse 43–52 sırayla denenir. Son çare olarak aynı sıra 20 döngülük sabit bloklarla tekrarlanır. Bloklar koşul dizilerini bölebilir. Kullanılan yöntem ve sıfır tabanlı dış kat split_metadata.json içinde kayıtlıdır.

Her turda üç bölüm de tüm sınıfları kapsar ve grup kümeleri ikili olarak ayrıktır. Her geliştirme satırı bir kez doğrulanır. Test iç bölmelere girmez. Farklı zamanlarda tekrarlanan aynı deney koşulu ayrı gruplarda bulunabilir.

## Kalite raporu

Her kanalın tüm ölçümleri üzerinden nüfus standart sapması ve çeyrekler hesaplanır. IQR = Q3 − Q1. Q1 − 1,5 × IQR altındaki ve Q3 + 1,5 × IQR üzerindeki değerler yalnızca betimsel amaçla sayılır. Bunlar arıza işareti olabilir. Ölçümler değiştirilmez, silinmez veya model ön işleme eşikleri olarak kullanılmaz.

`prepare(raw)` sensör yolları, boyutları, değişiklik zamanları ve kalite raporu özeti aynıysa önceki kalite analizini kullanır. Tam analiz için proje kökünde `python -m src.data` çalıştırılır.
