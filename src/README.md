# src/

Model ve deney kodları. Çalıştırma sırası ve komutlar için ana README'ye bakın.

| Dosya | İş paketi (sorumlu) | Ne yapar |
|---|---|---|
| `veri_indir.py` | İP1 (Yusuf) | Zenodo paketini indirir, 799 görüntüyü ve etiket dağılımlarını doğrular |
| `ortak.py` | koordinasyon (Bilal) | Yollar; yazarların kodunu (veri, bölmeler, CNN, Swin-T, eşik seçimi) değiştirmeden içe aktarır |
| `egitim.py` | İP1 (Yusuf) | Yazarların eğitim döngüsü + kayıp eğrisi kaydı; CNN, Swin-T ve DINOv2 tarifleri |
| `tta.py` | İP2 (Yusuf) | Test zamanı yatay/dikey çevirme çoğaltması |
| `dinov2_model.py` | İP2 (Hazal) | Dondurulmuş DINOv2 ViT-S/14 + doğrusal katman |
| `deneyler.py` | İP2 (Hazal) | 5 bölme × 3 dal eğitimi, A-D yapılandırmaları (20 deney), modellerin ve sonuçların kaydı |
| `gradcam.py` | İP3 (Bilal) | Grad-CAM (CNN, Swin-T, DINOv2), siluet içi enerji oranı, örnek şekil |
| `analiz.py` | İP5 (Bilal; istatistik, ROC, karmaşıklık: Yusuf; ablation grafikleri: Hazal; hız ölçümü, karşılaştırma grafiği: Bulut) | Karşılaştırma ve ablation tabloları, hipotez kararları, McNemar, alt tür analizi, hız ölçümü, grafikler |
| `rapor_olustur.py` | İP5 (Bilal) | Ödev 2 deney raporunu (.docx) sonuç dosyalarından üretir |
| `tamamlayicilik.py` | İP5 (Bilal) | CNN ile omurga dallarının olasılık korelasyonu ve ortak kaçırdığı kusurlar |
| `dil.py` | İP5 (Bilal) | Grafiklerin İngilizce kopyaları (results/figures/en/) |
| `ek_sekiller.py` | İP5 (Bilal) | Akış şeması ve örnek görüntü şekillerinin İngilizce sürümü |
