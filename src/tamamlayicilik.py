"""
İP5 - Dalların birbirini ne kadar tamamladığı (topluluk çeşitliliği).

Her bölmede CNN'in test olasılıkları ile omurga dalının (Swin-T / DINOv2)
olasılıkları arasındaki Pearson korelasyonu ve iki dalın aynı anda yanlış
sınıflandırdığı kusurlu fındık oranı (her dal kendi doğrulama eşiğiyle) hesaplanır.
Düşük korelasyon ve az ortak hata, topluluk için daha iyi tamamlayıcılık demektir.

Kullanım: python src/tamamlayicilik.py   -> results/tablolar/tamamlayicilik.csv
"""

import json

import numpy as np
import pandas as pd

import ortak


def main():
    kayit = []
    for s in ortak.SPLIT_SEEDS:
        r = json.loads((ortak.RESULTS_DIR / "runs" / f"seed_{s}.json").read_text(encoding="utf-8"))
        g, yv, yt = r["gorunum_olasiliklari"], np.array(r["val_y"]), np.array(r["test_y"])
        tahmin = {}
        for d in ("cnn", "swin", "dinov2"):
            t, _ = ortak.find_best_threshold(np.array(g[d]["val"]["orijinal"]), yv)
            tahmin[d] = np.array(g[d]["test"]["orijinal"]) >= t
        cnn = np.array(g["cnn"]["test"]["orijinal"])
        kusur = yt == 1
        for om in ("swin", "dinov2"):
            p = np.array(g[om]["test"]["orijinal"])
            cnn_yanlis = ~tahmin["cnn"] & kusur
            om_yanlis = ~tahmin[om] & kusur
            kayit.append({
                "seed": s, "omurga": om,
                "korelasyon": float(np.corrcoef(cnn, p)[0, 1]),
                "ortak_kacirilan": int((cnn_yanlis & om_yanlis).sum()),
                "cnn_kacirilan": int(cnn_yanlis.sum()), "omurga_kacirilan": int(om_yanlis.sum()),
                "ortak_oran": float((cnn_yanlis & om_yanlis).sum() / max(1, cnn_yanlis.sum())),
            })
    df = pd.DataFrame(kayit)
    df.to_csv(ortak.RESULTS_DIR / "tablolar" / "tamamlayicilik.csv", index=False)
    print(df.groupby("omurga")[["korelasyon", "ortak_kacirilan", "cnn_kacirilan", "omurga_kacirilan", "ortak_oran"]]
          .agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
