"""
Grafiklerin İngilizce kopyaları (İngilizce makale için).

Grafik önce Türkçe kaydedilir; ardından şekildeki tüm metinler (başlıklar, eksen
yazıları, tik etiketleri, lejant) aşağıdaki sözlükle çevrilip results/figures/en/
altına aynı adla kaydedilir. Sayılar ve çizimler değişmez.
"""

import matplotlib.text

# Metnin tamamı birebir eşleşirse
TAM = {
    "yok": "none", "yatay": "horizontal", "dikey": "vertical", "yatay+dikey": "horiz.+vert.",
    "Sağlam": "Healthy", "Kusurlu": "Defective", "Tahmin": "Predicted", "Gerçek": "True",
    "Epok": "Epoch", "Kayıp": "Loss", "%": "%",
}

# Metnin içinde geçen parçalar (uzundan kısaya sırayla uygulanır)
PARCA = {
    "Eğitim ve doğrulama kayıp eğrileri (bölme 42; noktalı çizgi: seçilen epok)":
        "Training and validation loss curves (split 42; dotted line: selected epoch)",
    "Doğruluk-epok eğrileri (kalın: bölme 42, soluk: diğer bölmeler)":
        "Accuracy-epoch curves (bold: split 42, faint: other splits)",
    "Makale, tekrar ve önerilen yöntem (5 bölme ort. ± std)":
        "Paper, reproduction and proposed method (5 splits, mean ± std)",
    "Ablation: omurga ve TTA'nın katkısı (çubuk: ortalama ± std, nokta: bölmeler)":
        "Ablation: contribution of backbone and TTA (bar: mean ± std, dots: splits)",
    "Grad-CAM enerjisinin fındık silueti içindeki payı (5 bölme, test)":
        "Share of Grad-CAM energy inside the kernel silhouette (5 splits, test)",
    "Kusur alt türlerine göre duyarlılık (5 bölme birleşik)": "Recall by defect subtype (5 splits pooled)",
    "Yanlış pozitif oranı (1 - sağlam duyarlılığı)": "False positive rate (1 - healthy recall)",
    "Doğru pozitif oranı (kusur duyarlılığı)": "True positive rate (defect recall)",
    "Karmaşıklık matrisleri (5 bölme toplamı)": "Confusion matrices (sum over 5 splits)",
    "ROC eğrileri (5 bölmenin test kümeleri)": "ROC curves (test sets of 5 splits)",
    "TTA bileşenlerinin ayrı katkısı": "Separate contribution of TTA components",
    "Doğrulama dengeli doğruluğu (%)": "Validation balanced accuracy (%)",
    "Çıkarım süresi (ms/görüntü, CPU)": "Inference time (ms/image, CPU)",
    "Kaçırılan kusur (FN / bölme)": "Missed defects (FN / split)",
    "Siluet içi enerji oranı": "In-silhouette energy ratio",
    "Gerçek sınıf: sağlam": "True class: healthy",
    "Gerçek sınıf: kusurlu": "True class: defective",
    "siluetin alan payı": "silhouette area share",
    "Veri seti dağılımı": "Dataset distribution",
    "Hız-doğruluk dengesi": "Speed-accuracy trade-off",
    "Test zamanı çevirme": "Test-time flipping",
    "Kokarca böceği hasarı": "Stink bug damage",
    "Yağ acılaşması": "Rancidity",
    "Gizli çürük": "Hidden rot",
    "Çürük": "Rotten",
    "Görüntü sayısı": "Number of images",
    "Dengeli doğruluk (%)": "Balanced accuracy (%)",
    "Kusur duyarlılığı (%)": "Defect recall (%)",
    "Dengeli doğruluk": "Balanced accuracy",
    "Kusur duyarlılığı": "Defect recall",
    "Sağlam duyarlılığı": "Healthy recall",
    "Makale\n(Sportelli vd.)": "Paper\n(Sportelli et al.)",
    "Bizim tekrarımız\n(A)": "Our reproduction\n(A)",
    "Önerilen\n(D)": "Proposed\n(D)",
    "Eğitim kaybı": "Training loss",
    "Doğrulama kaybı": "Validation loss",
    "(dondurulmuş)": "(frozen)",
    "Doğru kusurlu (TP)": "True defect (TP)",
    "Doğru sağlam (TN)": "True healthy (TN)",
    "Kaçırılan kusur (FN)": "Missed defect (FN)",
    "Yanlış alarm (FP)": "False alarm (FP)",
    "; sağlam ": "; healthy ",
    ", kusurlu ": ", defective ",
    "Sağlam": "Healthy",
}


def cevir_metin(s):
    if s in TAM:
        return TAM[s]
    for tr in sorted(PARCA, key=len, reverse=True):
        s = s.replace(tr, PARCA[tr])
    return s


def ingilizce_kaydet(fig, dosya, **kw):
    """Şekildeki metinleri çevirip dosyayı figures/en/ altına kaydeder."""
    # Tik etiketleri çizim sırasında yeniden üretildiği için eksen üzerinden sabitlenir
    fig.canvas.draw()
    for ax in fig.axes:
        for eksen in (ax.xaxis, ax.yaxis):
            eski = [t.get_text() for t in eksen.get_ticklabels()]
            yeni = [cevir_metin(s) if s else s for s in eski]
            if yeni != eski:
                eksen.set_ticks(eksen.get_ticklocs())
                eksen.set_ticklabels(yeni)
    for t in fig.findobj(matplotlib.text.Text):
        metin = t.get_text()
        if metin:
            t.set_text(cevir_metin(metin))
    hedef = dosya.parent / "en" / dosya.name
    hedef.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hedef, **kw)
