# Ödev 2 raporu yorum metni (src/rapor_olustur.py bu dosyadan .docx üretir)

## 1. Deney düzeni

Temel makale olarak Sportelli ve arkadaşlarının (2026) fındık içi X-ray kıyaslaması seçilmiştir. Veri seti 799 gri tonlu fındık içi X-ray görüntüsünden oluşur. Uzman düzeltmeli etiketlerde 153 sağlam ve 646 kusurlu görüntü vardır; kusurlar kokarca böceği hasarı, gizli çürük, yağ acılaşması ve çürük olmak üzere dört alt türdür. Makalenin en iyi yöntemi küçük bir CNN ile dondurulmuş Swin-T'nin olasılık ortalamasıdır (ens_avg_bce_frozen, %86,26 ± 1,80 dengeli doğruluk).

Yazarların açık kodu değiştirilmeden kullanılmış ve aynı beş grup bazlı bölme (tohumlar 42, 123, 456, 789, 2024; %70 eğitim, %15 doğrulama, %15 test, aynı numunenin görüntüleri tek kümede) kurulmuştur. Dört yapılandırma her bölmede eğitilmiştir: A = CNN + Swin-T (temel yöntemin tekrarı), B = A + test zamanı çevirme (TTA), C = CNN + dondurulmuş DINOv2 ViT-S/14, D = C + TTA (önerilen yöntem). TTA, görüntünün orijinali, yatay çevrilmişi ve dikey çevrilmişi için olasılıkların ortalamasıdır. Karar eşiği her yapılandırmada doğrulama kümesinde 0,10–0,90 aralığında seçilmiştir. Toplam 4 × 5 = 20 deney yapılmıştır.

Ortam: NVIDIA RTX 4070 Laptop (8 GB), Intel i7-13650HX, Windows 11, Python 3.13, PyTorch 2.10 (CUDA 13.0), timm 1.0.32. Yazarların referans ortamı A100, Ubuntu 20.04, Python 3.12 ve CUDA 12.8'dir. Bir bölmenin üç dalının eğitimi yaklaşık 6 dakika sürmüştür.

## 2. Karşılaştırma tablosu

[TABLO:karsilastirma]

Makalenin sonucu başarıyla tekrarlanmıştır: bizim tekrarımız (A) ortalamada makaleden yalnızca 0,22 puan farklıdır ve tüm metrikler makaledeki aralıklar içindedir. Bölme bazında fark −3,1 ile +2,8 puan arasında değişmektedir; 456 numaralı bölmede sonuç birebir aynıdır. Tek dallar da makaleye yakındır (CNN %82,60, makalede %81,53; Swin-T %82,98, makalede %81,19).

Önerilen yöntem (D) dengeli doğrulukta temel yöntemi geçememiştir (%85,29, A'dan 1,18 puan düşük; beş bölmenin yalnızca birinde A'dan iyi). Buna karşılık D bölme başına yalnızca 1,0 yanlış alarm vermiş, sağlam duyarlılığı %96,12'ye çıkmış ve bölmeler arası değişkenlik azalmıştır (std 3,32'den 2,07'ye). Bedeli, bölme başına yaklaşık 5 kusurlu fındığın daha kaçırılmasıdır. İki topluluğun ROC-AUC değerleri neredeyse aynıdır (0,913 ve 0,917).

## 3. Ablation çalışması

[TABLO:ablation]

[ŞEKİL:ablation.png] Şekil 1. Ablation sonuçları: çubuklar 5 bölmenin ortalaması ve standart sapması, noktalar tek tek bölmelerdir.

Hipotezler, öneride belirlenen kurala göre değerlendirilmiştir: bir fark ancak beş bölmenin en az dördünde aynı yönde ve ortalama fark bölmeler arası farkların standart sapmasından büyükse desteklenmiş sayılır.

- H1 (omurga, C vs A): DINOv2, Swin-T'nin yerine geçince dengeli doğruluk ortalama 2,45 puan düşmüştür (5 bölmenin 1'inde lehte). Desteklenmedi. Birleşik McNemar testi: p < 0,001.
- H2 (TTA ve kaçırılan kusur, B vs A ve D vs C): TTA yanlış negatif sayısını anlamlı biçimde azaltmamıştır (Swin-T'de +0,6, DINOv2'de −1,8 FN / bölme). Desteklenmedi.
- TTA'nın dengeli doğruluğa etkisi omurgaya bağlıdır: DINOv2'li toplulukta beş bölmenin dördünde artış (ortalama +1,27 puan, karar kuralına göre destekleniyor), Swin-T'li toplulukta ortalama −0,81 puan.
- TTA her iki toplulukta bölmeler arası değişkenliği azaltmıştır (A: 3,32 → B: 2,04; C: 2,78 → D: 2,07).

## 4. Ek analizler

[TABLO:tek_dal]

DINOv2 tek başına Swin-T ile eşdeğerdir (%82,58'e karşı %82,98; ROC-AUC 0,892'ye karşı 0,888) ve bölmeler arasında daha kararlıdır. Düşüş, CNN ile birleştirildiğinde ortaya çıkmaktadır: DINOv2 dalı kendi eşiğinde bölme başına daha fazla kusur kaçırmakta (28,4'e karşı 25,2) ve CNN'in kaçırdığı kusurların daha büyük kısmını o da kaçırmaktadır (%62'ye karşı %58). Kusur alt türlerine bakıldığında farkın büyük kısmı en kalabalık alt tür olan kokarca böceği hasarından gelmektedir (316 örnekte duyarlılık A'da %79,7, D'de %72,8). Çürük fındıkların tamamı tüm yapılandırmalarda yakalanmıştır.

[ŞEKİL:alt_tur.png] Şekil 2. Kusur alt türlerine göre duyarlılık (5 bölmenin test kümeleri birleşik).

Grad-CAM analizi beş bölmenin test kümelerindeki 637 görüntünün tamamında yapılmıştır. Fındık silueti görüntünün ortalama %21,6'sını kaplarken ısı haritası enerjisinin siluet içinde kalan payı CNN'de %50,6, Swin-T'de %55,1, DINOv2'de %48,1'dir; yani üç dal da fındığa rastgele bir haritanın yaklaşık 2,3–2,5 katı odaklanmaktadır. Kusurlu tahminlerde DINOv2 haritaları iç yapıdaki küçük bölgelere odaklanırken, sağlam tahminlerde arka plana dağılmaktadır.

[ŞEKİL:gradcam_ornekler.png] Şekil 3. 42 numaralı bölmenin test kümesinden örnekler için üç dalın Grad-CAM ısı haritaları.

Hız (son ölçüm, tek görüntü): GPU'da A 14,6 ms, D 20,6 ms; CPU'da A 85,9 ms, D 214,4 ms. DINOv2 omurgası Swin-T'den daha az parametreye sahiptir (22,05 M'ye karşı 27,94 M) ve GPU'da yaklaşık 2 kat hızlıdır. Dizüstü bilgisayarda tekrarlanan ölçümlerde mutlak süreler iki kata kadar değişmiş, sıralama ise korunmuştur.

## 5. Kısa yorum

- Temel makalenin sonucu farklı donanım ve yazılım sürümleriyle bağımsız olarak doğrulanmıştır (%86,47'ye karşı %86,26).
- Öz-denetimli DINOv2, bu görevde ImageNet'te etiketli ön eğitilmiş Swin-T'nin yerini alamamıştır: tek başına eşdeğer, ama CNN'in hatalarını daha az telafi ediyor. Bu, önerideki risk tablosunda öngörülen olumsuz sonuçtur ve makalede açıkça raporlanmaktadır.
- TTA'nın etkisi modele bağlıdır: DINOv2 topluluğunda yararlı, Swin-T topluluğunda değil. Her iki durumda sonuçları daha kararlı hale getirmiştir.
- Önerilen yöntem daha az yanlış alarm, daha düşük değişkenlik ve daha hızlı bir omurga sunmakta, ancak daha çok kusur kaçırmaktadır. ROC-AUC'ler aynı olduğundan kaçırılan kusurun daha pahalı sayıldığı bir eşik seçimi bu dengeyi değiştirebilir; bu gelecek çalışma olarak önerilmiştir.
- Test kümeleri küçüktür (yaklaşık 128 görüntü, 25 sağlam); tek bir sağlam fındık dengeli doğruluğu yaklaşık 2 puan değiştirebilir. Bu nedenle tüm sonuçlar 5 bölmenin ortalaması ve bölme bazlı eşleştirilmiş karşılaştırmalarla verilmiştir.

## 6. Çalışan prototip

Gradio ile yazılan arayüz (app/app.py) bir fındık X-ray görüntüsü yüklendiğinde önerilen yöntemle (D) sağlam/kusurlu kararını, kusur olasılığını, iki dalın ayrı olasılıklarını, DINOv2 ve CNN dallarının Grad-CAM ısı haritalarını ve işlem süresini göstermektedir. Tüm işlem CPU'da görüntü başına yaklaşık 1–2 saniye sürmektedir. Arayüzde test kümesinden altı örnek görüntü hazırdır. 2–3 dakikalık demo videosunun bağlantısı raporun başında verilmiştir.

[ŞEKİL:hiz_dogruluk.png] Şekil 4. Hız ve doğruluk dengesi (CPU, tek görüntü).

## 7. Çalıştırma

Tüm kod, eğitilmiş model ağırlıkları ve sonuçlar GitHub deposundadır. Kurulum ve çalıştırma adımları depodaki README dosyasında verilmiştir. Kısaca: python src/veri_indir.py (veri), python src/deneyler.py (20 deney), python src/analiz.py (tablolar ve grafikler), python src/gradcam.py (Grad-CAM analizi), python app/app.py (prototip).

Yapay zekâ kullanımı: Kodların ve metinlerin hazırlanmasında yapay zekâ destekli bir asistan (Anthropic Claude) kullanılmıştır. Rapordaki tüm sayılar depodaki kodun çalıştırılmasıyla üretilmiş sonuç dosyalarından otomatik olarak alınmıştır.
