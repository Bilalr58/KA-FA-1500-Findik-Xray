# Fındık X-ray Projesi · KA-FA 1500

Görüntü İşleme dersi dönem projesi. X-ray görüntülerinden fındık içlerinin **sağlam / kusurlu** olarak sınıflandırılması ve modelin kararlarının ısı haritasıyla açıklanması.

**Proje adı:** X-ray Görüntülerinden Fındık İçi Kusurlarının Öz-Denetimli Temel Model (DINOv2) ile Sınıflandırılması ve Model Kararlarının Grad-CAM ile Açıklanması

**Danışman:** Dr. Öğr. Üyesi Emin Güney · Sakarya Uygulamalı Bilimler Üniversitesi, Teknoloji Fakültesi, Bilgisayar Mühendisliği

**Alanlar:** Teknik 1 (Sınıflandırma ve özellik çıkarımı) + 7 (Açıklanabilir yapay zekâ) · Uygulama 49 (Gıda Güvenliği ve Kalitesi)

**Demo videosu:** [Google Drive](https://drive.google.com/drive/folders/1mNoFrV-3UNM1kW6ZEaE9o2VYm89nVVJi)

## Ekip

| Üye | Numara | GitHub | Sorumlu olduğu kısım | Kod |
|---|---|---|---|---|
| Yusuf Arı | 23010903030 | @YusufArii | İP1 tekrarlama, TTA, istatistiksel testler | `src/veri_indir.py`, `src/egitim.py`, `src/tta.py` |
| Hazal Küçükyeğen | 23010903100 | @haz-all | İP2 DINOv2 omurgası, ablation | `src/dinov2_model.py`, `src/deneyler.py` |
| Bilal Kuruçay | 23010903084 | @Bilalr58 | İP3 Grad-CAM, İP5 analiz, koordinasyon | `src/gradcam.py`, `src/analiz.py`, `src/ortak.py`, `paper/` |
| Bulut Yüksel | 23010903088 | @Luzen41 | İP4 Gradio prototipi, depo, README | `app/app.py`, `README.md`, `requirements.txt` |

## Ne yaptık?

Temel makale: Sportelli vd. (2026), *Automated binary classification of hazelnut X-ray images: A deep-learning benchmark for quality assessment*, [arXiv:2608.11759](https://doi.org/10.48550/arXiv.2608.11759). Yazarlar 799 fındık içi X-ray görüntüsünü ve kodlarını açık paylaşmış ([Zenodo, 10.5281/zenodo.21739932](https://doi.org/10.5281/zenodo.21739932)). En iyi yöntemleri: küçük bir CNN ile dondurulmuş Swin-T'nin olasılık ortalaması, **%86,26 ± 1,80 dengeli doğruluk**.

1. **Tekrarlama:** Yazarların kodu (veri yükleme, bölmeler, CNN, Swin-T, eşik seçimi değiştirilmeden) aynı 5 grup bazlı bölmede çalıştırıldı.
2. **Geliştirme:** Swin-T yerine öz-denetimli **DINOv2 ViT-S/14** omurgası (dondurulmuş + doğrusal katman) ve test zamanı yatay/dikey çevirme çoğaltması (**TTA**).
3. **Ablation:** 4 yapılandırma × 5 bölme = 20 deney.

   | | Omurga | TTA |
   |---|---|---|
   | A | Swin-T | yok (temel yöntem) |
   | B | Swin-T | var |
   | C | DINOv2 | yok |
   | D | DINOv2 | var (önerilen) |

4. **Açıklama:** Grad-CAM ısı haritaları ve ısı haritası enerjisinin fındık silueti içindeki payı.
5. **Prototip:** X-ray yüklenince karar, olasılık ve ısı haritası gösteren Gradio arayüzü.

Sonuçlar: `results/tablolar/` (CSV), `results/figures/` (grafikler), `results/ozet.json`.

## Kurulum

Python 3.12 veya 3.13 önerilir. Komutlar repo kök klasöründen çalıştırılır.

```bash
# 0) Depoyu indir
git clone https://github.com/Bilalr58/KA-FA-1500-Findik-Xray.git
cd KA-FA-1500-Findik-Xray

# 1) Sanal ortam
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 2) PyTorch (NVIDIA GPU varsa CUDA sürümü; yoksa satırın sonundaki --index-url kısmını silin)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130

# 3) Diğer paketler
pip install -r requirements.txt
```

## Çalıştırma

```bash
# Veri setini indir ve kontrol et (data/raw/ altına, ~6 MB)
python src/veri_indir.py

# 20 deney: 5 bölme × (CNN, Swin-T, DINOv2) eğitimi + A-D yapılandırmaları
# RTX 4070 Laptop GPU'da bölme başına ~6-10 dk. Modeller models/ altına,
# sonuçlar results/runs/ altına yazılır. Biten bölmeler atlanır.
python src/deneyler.py

# Tablolar, istatistiksel testler ve grafikler (Türkçe + results/figures/en/ İngilizce)
python src/analiz.py          # kayıtlı hız ölçümünü kullanır
python src/analiz.py --hiz    # çıkarım süresini yeniden ölçer
python src/tamamlayicilik.py  # dalların korelasyonu ve ortak hataları
python src/ek_sekiller.py     # akış şeması ve örnek görüntülerin İngilizce sürümü

# Grad-CAM analizi (637 test görüntüsü), enerji ve örnek ısı haritası şekilleri
python src/gradcam.py

# Ödev 2 deney raporu (.docx) ve makale PDF'leri (pdflatex + bibtex gerekir)
python src/rapor_olustur.py
python paper/derle.py tr en --zip

# Prototip arayüzü -> http://127.0.0.1:7860
python app/app.py          # GPU
python app/app.py --cpu    # GPU olmadan
```

İlk çalıştırmada Swin-T (download.pytorch.org) ve DINOv2 (Hugging Face, `timm/vit_small_patch14_dinov2.lvd142m`) ağırlıkları otomatik indirilir. Eğitilmiş modellerimiz `models/seed_<bölme>/` altındadır (CNN ~1,7 MB, doğrusal katmanlar birkaç KB); prototip bunları kullanır, yeniden eğitim gerekmez.

## Klasörler

```
src/          Deney kodları (yukarıdaki tabloda kimin hangi dosyadan sorumlu olduğu)
app/          Gradio arayüzü ve örnek görüntüler
models/       Eğitilmiş ağırlıklar (5 bölme)
results/      Bölme bazlı sonuçlar (runs/), tablolar, grafikler, Grad-CAM analizi
paper/        Makale: Türkçe ve İngilizce elsarticle LaTeX kaynakları
docs/         Ödev 1 önerisi, ders yönergesi, deney raporu (Ödev 2)
```

## Kurallar

- **Veri seti repoya yüklenmez.** `src/veri_indir.py` ile Zenodo'dan indirilir; `data/` klasörü `.gitignore`'da.
- Her sonuç **5 bölmenin ortalaması ± standart sapma** olarak raporlanır; tek bölmeye bakılarak karar verilmez.
- Yazarların kodu `data/raw/zenodo-hazelnut-xray-1.0.0/code/` altından değiştirilmeden içe aktarılır (`src/ortak.py`).
- Yapay zekâ desteği alınan yerler raporda ve makalede beyan edilmiştir.

## Lisans ve atıf

Veri: Sportelli vd. (2026), CC BY 4.0. Yazarların kodu: MIT. `app/ornekler/` altındaki birkaç örnek görüntü bu veri setinden alınmıştır (CC BY 4.0).
