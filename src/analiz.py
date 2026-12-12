"""
İP5 - Kapsamlı değerlendirme: tablolar, istatistiksel testler ve grafikler.

Girdi : results/runs/seed_*.json (deneyler.py), makalenin referans sonuçları
Çıktı : results/ozet.json, results/tablolar/*.csv, results/figures/*.png

  - Karşılaştırma tablosu: makalenin sonucu / bizim tekrarımız / önerilen yöntem
  - Ablation (A-D): dengeli doğruluk, kusur ve sağlam duyarlılığı, FN, FP, ROC-AUC
  - Hipotez kararları (H1: C>A, H2: TTA FN'yi azaltır) - öneri dosyasındaki kural:
    fark beş bölmenin en az dördünde aynı yönde VE ortalama fark, bölmeler arası
    farkların standart sapmasından büyük
  - McNemar testi (kesin, iki yönlü), her bölmede ve 5 bölme birleşik
  - Yatay/dikey çevirmenin ayrı katkısı
  - Kusur alt türlerine göre duyarlılık
  - Hız (ms/görüntü, GPU ve CPU) ve parametre sayısı

Kullanım: python src/analiz.py [--hiz]
  --hiz  çıkarım süresini yeniden ölçer (yoksa kayıtlı results/tablolar/hiz.csv kullanılır;
         dizüstü bilgisayarda süreler ısıl duruma göre değiştiği için makaledeki değerler bu dosyadandır)
"""

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402

import ortak  # noqa: E402
from dil import ingilizce_kaydet  # noqa: E402

YAP = ["A", "B", "C", "D"]
YAP_AD = {"A": "A: CNN+Swin", "B": "B: CNN+Swin+TTA", "C": "C: CNN+DINOv2", "D": "D: CNN+DINOv2+TTA"}
RENK = {"A": "#7f8c8d", "B": "#95a5a6", "C": "#2e86c1", "D": "#c0392b"}
METRIKLER = ["balanced_accuracy", "defect_recall", "healthy_recall", "fn", "fp", "roc_auc"]
ALT_TUR_TR = {"cimiciato": "Kokarca böceği hasarı", "oleata": "Yağ acılaşması",
              "avariato": "Gizli çürük", "rotten": "Çürük"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 220})


def yukle():
    runs = []
    for s in ortak.SPLIT_SEEDS:
        f = ortak.RESULTS_DIR / "runs" / f"seed_{s}.json"
        if f.exists():
            runs.append(json.loads(f.read_text(encoding="utf-8")))
    if len(runs) < len(ortak.SPLIT_SEEDS):
        print(f"UYARI: {len(runs)}/{len(ortak.SPLIT_SEEDS)} bölme bulundu")
    return runs


def referans():
    ref = json.loads(ortak.REFERANS_JSON.read_text(encoding="utf-8"))
    satir = {}
    for r in ref["runs"]:
        satir[r["split_seed"]] = {k: r["reassessed"][k] for k in ("cnn_bce", "swin_frozen", "ens_avg_bce_frozen")}
    return ref, satir


def ozet_tablo(runs):
    kayit = []
    for r in runs:
        for y in YAP:
            m = r["yapilandirmalar"][y]
            kayit.append({"seed": r["split_seed"], "yap": y, **{k: m[k] for k in METRIKLER}, "esik": m["threshold"]})
    return pd.DataFrame(kayit)


def ort_std(seri, yuzde=True):
    k = 100 if yuzde else 1
    return f"{seri.mean() * k:.2f} ± {seri.std(ddof=0) * k:.2f}" if yuzde else f"{seri.mean():.1f} ± {seri.std(ddof=0):.1f}"


def hipotez(df, a, b, metrik, buyuk_iyi=True):
    """b'nin a'ya göre üstünlüğü: kural = >=4/5 bölmede aynı yön ve |ort fark| > std(fark)."""
    pa = df[df.yap == a].set_index("seed")[metrik]
    pb = df[df.yap == b].set_index("seed")[metrik]
    fark = (pb - pa) if buyuk_iyi else (pa - pb)
    lehte = int((fark > 0).sum())
    aleyhte = int((fark < 0).sum())
    destek = lehte >= 4 and fark.mean() > fark.std(ddof=0)
    return {"karsilastirma": f"{b} vs {a}", "metrik": metrik, "farklar": fark.round(4).tolist(),
            "ort_fark": float(fark.mean()), "std_fark": float(fark.std(ddof=0)),
            "lehte_bolme": lehte, "aleyhte_bolme": aleyhte, "esit_bolme": int((fark == 0).sum()),
            "destekleniyor": bool(destek)}


def mcnemar(runs, a, b):
    """Kesin McNemar: a doğru/b yanlış (n01) ve a yanlış/b doğru (n10) sayıları."""
    n01 = n10 = 0
    bolme = []
    for r in runs:
        y = np.array(r["test_y"])
        ta = np.array(r["test_olasiliklari"][a]) >= r["yapilandirmalar"][a]["threshold"]
        tb = np.array(r["test_olasiliklari"][b]) >= r["yapilandirmalar"][b]["threshold"]
        da, db = ta == y, tb == y
        x01, x10 = int((da & ~db).sum()), int((~da & db).sum())
        p = binomtest(min(x01, x10), x01 + x10, 0.5).pvalue if x01 + x10 else 1.0
        bolme.append({"seed": r["split_seed"], "n01": x01, "n10": x10, "p": float(p)})
        n01, n10 = n01 + x01, n10 + x10
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"karsilastirma": f"{a} vs {b}", f"yalniz_{a}_dogru": n01, f"yalniz_{b}_dogru": n10,
            "p_birlesik": float(p), "bolmeler": bolme}


def gorunum_katkisi(runs):
    """CNN+DINOv2 için hangi çevirmenin ne kattığı (orijinal / +yatay / +dikey / hepsi)."""
    kombin = {"orijinal": ("orijinal",), "orijinal+yatay": ("orijinal", "yatay"),
              "orijinal+dikey": ("orijinal", "dikey"), "orijinal+yatay+dikey": ("orijinal", "yatay", "dikey")}
    kayit = []
    for omurga in ("swin", "dinov2"):
        for ad, gs in kombin.items():
            for r in runs:
                g = r["gorunum_olasiliklari"]
                val = (np.mean([g["cnn"]["val"][x] for x in gs], 0) + np.mean([g[omurga]["val"][x] for x in gs], 0)) / 2
                test = (np.mean([g["cnn"]["test"][x] for x in gs], 0) + np.mean([g[omurga]["test"][x] for x in gs], 0)) / 2
                t, _ = ortak.find_best_threshold(val, np.array(r["val_y"]))
                m = ortak.eval_binary(test, np.array(r["test_y"]), t)
                kayit.append({"omurga": omurga, "gorunumler": ad, "seed": r["split_seed"], **m})
    return pd.DataFrame(kayit)


def alt_tur(runs):
    kayit = []
    for r in runs:
        for y in YAP:
            p = np.array(r["test_olasiliklari"][y]) >= r["yapilandirmalar"][y]["threshold"]
            for i, o in enumerate(r["test_ornekleri"]):
                kayit.append({"seed": r["split_seed"], "yap": y, "coarse": o["simplified_label"],
                              "y": r["test_y"][i], "tahmin": int(p[i])})
    df = pd.DataFrame(kayit)
    kusur = df[df.coarse != "healthy"]
    tab = kusur.groupby(["coarse", "yap"]).apply(lambda d: d.tahmin.mean(), include_groups=False).unstack()
    n = kusur[kusur.yap == "A"].groupby("coarse").size()
    tab["n"] = n
    return tab


def hiz_olc(tekrar=50):
    """Tek görüntü için ms (ısınma sonrası medyan) ve parametre sayıları."""
    from dinov2_model import make_dinov2_frozen
    sonuc = []
    modeller = {"cnn": ortak.make_cnn(), "swin": ortak.make_swin_frozen(), "dinov2": make_dinov2_frozen()}
    param = {k: sum(p.numel() for p in m.parameters()) for k, m in modeller.items()}
    egit = {k: sum(p.numel() for p in m.parameters() if p.requires_grad) for k, m in modeller.items()}
    cihazlar = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for cihaz in cihazlar:
        sure = {}
        for ad, m in modeller.items():
            m = m.to(cihaz).eval()
            x = torch.randn(1, 1 if ad == "cnn" else 3, 224, 224, device=cihaz)
            olcum = []
            with torch.no_grad():
                for i in range(tekrar + 10):
                    if cihaz == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    m(x)
                    if cihaz == "cuda":
                        torch.cuda.synchronize()
                    if i >= 10:
                        olcum.append((time.perf_counter() - t0) * 1000)
            sure[ad] = float(np.median(olcum))
        for y in YAP:
            omurga = "swin" if y in "AB" else "dinov2"
            carpan = 3 if y in "BD" else 1
            sonuc.append({"cihaz": cihaz.upper(), "yap": y, "ms_goruntu": carpan * (sure["cnn"] + sure[omurga]),
                          "toplam_param_M": (param["cnn"] + param[omurga]) / 1e6,
                          "egitilen_param_M": (egit["cnn"] + egit[omurga]) / 1e6})
        for m in modeller.values():
            m.to("cpu")
    return pd.DataFrame(sonuc), param, egit


# ----------------------------------------------------------------------------- grafikler

def kaydet(fig, ad):
    ortak.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ortak.FIG_DIR / ad, bbox_inches="tight")
    ingilizce_kaydet(fig, ortak.FIG_DIR / ad, bbox_inches="tight")  # İngilizce makale için
    plt.close(fig)


def sekil_veri_dagilimi():
    df = ortak.load_dataset(dataset_path=ortak.REASSESSED_CSV)
    sira = ["healthy", "cimiciato", "oleata", "avariato", "rotten"]
    ad = {"healthy": "Sağlam", **ALT_TUR_TR}
    say = df.simplified_label.value_counts().reindex(sira)
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    renk = ["#27ae60"] + ["#c0392b"] * 4
    ax.bar([ad[s] for s in sira], say.values, color=renk)
    for i, v in enumerate(say.values):
        ax.text(i, v + 5, str(v), ha="center", fontsize=8)
    ax.set_ylabel("Görüntü sayısı")
    ax.set_title(f"Veri seti dağılımı (n={len(df)}; sağlam {say['healthy']}, kusurlu {len(df) - say['healthy']})")
    plt.setp(ax.get_xticklabels(), rotation=15)
    kaydet(fig, "veri_dagilimi.png")


def sekil_egitim_egrileri(runs):
    r = runs[0]
    ad = {"cnn": "CNN", "swin": "Swin-T (dondurulmuş)", "dinov2": "DINOv2 (dondurulmuş)"}
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6), sharey=False)
    for ax, k in zip(axes, ("cnn", "swin", "dinov2")):
        h = r["egitim"][k]["history"]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], label="Eğitim kaybı")
        ax.plot(ep, h["val_loss"], label="Doğrulama kaybı")
        ax.axvline(r["egitim"][k]["val_epoch"], ls=":", c="gray", lw=1)
        ax.set_title(ad[k])
        ax.set_xlabel("Epok")
    axes[0].set_ylabel("Kayıp")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Eğitim ve doğrulama kayıp eğrileri (bölme {r['split_seed']}; noktalı çizgi: seçilen epok)", y=1.04)
    kaydet(fig, "kayip_egrileri.png")

    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for k, c in zip(("cnn", "swin", "dinov2"), ("#7f8c8d", "#e67e22", "#2e86c1")):
        for i, rr in enumerate(runs):
            h = rr["egitim"][k]["history"]["val_balacc"]
            ax.plot(np.arange(1, len(h) + 1), np.array(h) * 100, c=c, alpha=0.8 if i == 0 else 0.25,
                    lw=1.4 if i == 0 else 0.8, label=ad[k] if i == 0 else None)
    ax.set_xlabel("Epok")
    ax.set_ylabel("Doğrulama dengeli doğruluğu (%)")
    ax.set_title("Doğruluk-epok eğrileri (kalın: bölme 42, soluk: diğer bölmeler)")
    ax.legend(fontsize=7)
    kaydet(fig, "dogruluk_epok.png")


def sekil_karsilastirma(tab):
    etiket = ["Makale\n(Sportelli vd.)", "Bizim tekrarımız\n(A)", "Önerilen\n(D)"]
    metr = [("balanced_accuracy", "Dengeli doğruluk"), ("defect_recall", "Kusur duyarlılığı"),
            ("healthy_recall", "Sağlam duyarlılığı")]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    w = 0.26
    for j, (k, _) in enumerate(metr):
        m = [tab[e][k][0] * 100 for e in ("makale", "A", "D")]
        s = [tab[e][k][1] * 100 for e in ("makale", "A", "D")]
        ax.bar(np.arange(3) + (j - 1) * w, m, w, yerr=s, capsize=2,
               color=["#34495e", "#e67e22", "#16a085"][j], label=metr[j][1])
    ax.set_xticks(range(3))
    ax.set_xticklabels(etiket)
    ax.set_ylabel("%")
    ax.set_ylim(40, 105)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    ax.set_title("Makale, tekrar ve önerilen yöntem (5 bölme ort. ± std)", pad=24)
    kaydet(fig, "karsilastirma.png")


def sekil_ablation(df):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
    for ax, (k, ad, k100) in zip(axes, (("balanced_accuracy", "Dengeli doğruluk (%)", 100),
                                        ("fn", "Kaçırılan kusur (FN / bölme)", 1))):
        for i, y in enumerate(YAP):
            v = df[df.yap == y][k].values * k100
            ax.bar(i, v.mean(), color=RENK[y], alpha=0.85, yerr=v.std(), capsize=3)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=10, c="k", zorder=3)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["A\nSwin", "B\nSwin+TTA", "C\nDINOv2", "D\nDINOv2+TTA"])
        ax.set_ylabel(ad)
        if k == "balanced_accuracy":
            lo = (df[k].min() * 100) - 8
            ax.set_ylim(max(0, lo), 100)
    fig.suptitle("Ablation: omurga ve TTA'nın katkısı (çubuk: ortalama ± std, nokta: bölmeler)", y=1.02)
    kaydet(fig, "ablation.png")


def sekil_roc(runs):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for y in YAP:
        yt = np.concatenate([r["test_y"] for r in runs])
        p = np.concatenate([r["test_olasiliklari"][y] for r in runs])
        fpr, tpr, _ = roc_curve(yt, p)
        aucs = [r["yapilandirmalar"][y]["roc_auc"] for r in runs]
        ax.plot(fpr, tpr, c=RENK[y], lw=1.6 if y in "AD" else 1,
                label=f"{YAP_AD[y]} (AUC {np.mean(aucs):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("Yanlış pozitif oranı (1 - sağlam duyarlılığı)")
    ax.set_ylabel("Doğru pozitif oranı (kusur duyarlılığı)")
    ax.set_title("ROC eğrileri (5 bölmenin test kümeleri)")
    ax.legend(fontsize=6.5, loc="lower right")
    kaydet(fig, "roc.png")


def sekil_karmasiklik(runs):
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), constrained_layout=True)
    for ax, y in zip(axes, ("A", "D")):
        cm = np.zeros((2, 2), int)
        for r in runs:
            t = np.array(r["test_olasiliklari"][y]) >= r["yapilandirmalar"][y]["threshold"]
            cm += confusion_matrix(r["test_y"], t.astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", c="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Sağlam", "Kusurlu"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Sağlam", "Kusurlu"] if y == "A" else [])  # sağ panelde tekrar etmesin
        ax.set_xlabel("Tahmin")
        ax.set_title(YAP_AD[y], fontsize=8)
    axes[0].set_ylabel("Gerçek")
    fig.suptitle("Karmaşıklık matrisleri (5 bölme toplamı)")
    kaydet(fig, "karmasiklik.png")


def sekil_alt_tur(tab):
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    sira = [k for k in ("cimiciato", "oleata", "avariato", "rotten") if k in tab.index]
    w = 0.2
    for i, y in enumerate(YAP):
        ax.bar(np.arange(len(sira)) + (i - 1.5) * w, tab.loc[sira, y] * 100, w, color=RENK[y], label=YAP_AD[y])
    ax.set_xticks(range(len(sira)))
    ax.set_xticklabels([f"{ALT_TUR_TR[s]}\n(n={int(tab.loc[s, 'n'])})" for s in sira], fontsize=7.5)
    ax.set_ylabel("Kusur duyarlılığı (%)")
    ax.set_title("Kusur alt türlerine göre duyarlılık (5 bölme birleşik)")
    ax.legend(fontsize=6.5, ncol=2)
    ax.set_ylim(0, 105)
    kaydet(fig, "alt_tur.png")


def sekil_hiz(hiz, df):
    fig, ax = plt.subplots(figsize=(4.4, 3))
    for _, h in hiz[hiz.cihaz == "CPU"].iterrows():
        v = df[df.yap == h.yap].balanced_accuracy * 100
        ax.errorbar(h.ms_goruntu, v.mean(), yerr=v.std(), fmt="o", c=RENK[h.yap], capsize=3, ms=7)
        ofset = (6, 8) if h.yap == "B" else (6, -10)  # B ve D etiketleri çakışmasın
        ax.annotate(YAP_AD[h.yap], (h.ms_goruntu, v.mean()), textcoords="offset points", xytext=ofset, fontsize=7)
    ax.set_xlim(right=hiz[hiz.cihaz == "CPU"].ms_goruntu.max() * 1.3)
    ax.set_xlabel("Çıkarım süresi (ms/görüntü, CPU)")
    ax.set_ylabel("Dengeli doğruluk (%)")
    ax.set_title("Hız-doğruluk dengesi")
    kaydet(fig, "hiz_dogruluk.png")


def sekil_gorunum(gk):
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    sira = ["orijinal", "orijinal+yatay", "orijinal+dikey", "orijinal+yatay+dikey"]
    for i, om in enumerate(("swin", "dinov2")):
        g = gk[gk.omurga == om].groupby("gorunumler").balanced_accuracy
        m, s = g.mean().reindex(sira) * 100, g.std(ddof=0).reindex(sira) * 100
        ax.bar(np.arange(4) + (i - 0.5) * 0.36, m, 0.36, yerr=s, capsize=2,
               color=["#e67e22", "#2e86c1"][i], label={"swin": "CNN+Swin", "dinov2": "CNN+DINOv2"}[om])
    ax.set_xticks(range(4))
    ax.set_xticklabels(["yok", "yatay", "dikey", "yatay+dikey"])
    ax.set_xlabel("Test zamanı çevirme")
    ax.set_ylabel("Dengeli doğruluk (%)")
    ax.set_ylim(max(0, gk.balanced_accuracy.min() * 100 - 10), 100)
    ax.legend(fontsize=7)
    ax.set_title("TTA bileşenlerinin ayrı katkısı")
    kaydet(fig, "tta_bilesenleri.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hiz", action="store_true", help="çıkarım süresini yeniden ölç")
    args = ap.parse_args()

    runs = yukle()
    ref, ref_satir = referans()
    df = ozet_tablo(runs)
    tab_dir = ortak.RESULTS_DIR / "tablolar"
    tab_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tab_dir / "bolme_bazli_sonuclar.csv", index=False)

    # Makale (yazarların referans dosyası, yeniden değerlendirilmiş etiketler, ens_avg_bce_frozen)
    seeds = [r["split_seed"] for r in runs]
    makale = pd.DataFrame([ref_satir[s]["ens_avg_bce_frozen"] for s in ortak.SPLIT_SEEDS])
    tab = {"makale": {k: (makale[k].mean(), makale[k].std(ddof=0)) for k in METRIKLER if k in makale}}
    for y in YAP:
        d = df[df.yap == y]
        tab[y] = {k: (d[k].mean(), d[k].std(ddof=0)) for k in METRIKLER}

    karsi = []
    for ad, anahtar in (("Makalenin sonucu (Sportelli vd., 2026)", "makale"),
                        ("Bizim tekrarladığımız sonuç (A)", "A"),
                        ("Geliştirilmiş yöntemin sonucu (D)", "D")):
        t = tab[anahtar]
        karsi.append({"Yöntem": ad,
                      "Dengeli doğruluk (%)": f"{t['balanced_accuracy'][0]*100:.2f} ± {t['balanced_accuracy'][1]*100:.2f}",
                      "Kusur duyarlılığı (%)": f"{t['defect_recall'][0]*100:.2f} ± {t['defect_recall'][1]*100:.2f}",
                      "Sağlam duyarlılığı (%)": f"{t['healthy_recall'][0]*100:.2f} ± {t['healthy_recall'][1]*100:.2f}",
                      "FN / bölme": f"{t['fn'][0]:.1f} ± {t['fn'][1]:.1f}",
                      "FP / bölme": f"{t['fp'][0]:.1f} ± {t['fp'][1]:.1f}",
                      "ROC-AUC": f"{t['roc_auc'][0]:.3f} ± {t['roc_auc'][1]:.3f}" if "roc_auc" in t else "-"})
    karsi = pd.DataFrame(karsi)
    karsi.to_csv(tab_dir / "karsilastirma.csv", index=False, encoding="utf-8-sig")

    abl = []
    for y in YAP:
        d = df[df.yap == y]
        abl.append({"Yapılandırma": YAP_AD[y],
                    "Dengeli doğruluk (%)": ort_std(d.balanced_accuracy),
                    "Kusur duyarlılığı (%)": ort_std(d.defect_recall),
                    "Sağlam duyarlılığı (%)": ort_std(d.healthy_recall),
                    "FN / bölme": ort_std(d.fn, False), "FP / bölme": ort_std(d.fp, False),
                    "ROC-AUC": f"{d.roc_auc.mean():.3f} ± {d.roc_auc.std(ddof=0):.3f}"})
    abl = pd.DataFrame(abl)
    abl.to_csv(tab_dir / "ablation.csv", index=False, encoding="utf-8-sig")

    # Tekrarlama: tek dallar ve topluluk, bölme bazında makale ile fark
    tekrar = []
    for r in runs:
        s = r["split_seed"]
        for bizim, onlar in (("cnn", "cnn_bce"), ("swin", "swin_frozen")):
            tekrar.append({"seed": s, "model": onlar, "makale": ref_satir[s][onlar]["balanced_accuracy"],
                           "bizim": r["tek_dal"][bizim]["balanced_accuracy"]})
        tekrar.append({"seed": s, "model": "ens_avg_bce_frozen", "makale": ref_satir[s]["ens_avg_bce_frozen"]["balanced_accuracy"],
                       "bizim": r["yapilandirmalar"]["A"]["balanced_accuracy"]})
    tekrar = pd.DataFrame(tekrar)
    tekrar["fark"] = tekrar.bizim - tekrar.makale
    tekrar.to_csv(tab_dir / "tekrarlama_bolme_bazli.csv", index=False)

    tek_dal = []
    for k in ("cnn", "cnn_tta", "swin", "swin_tta", "dinov2", "dinov2_tta"):
        v = pd.DataFrame([r["tek_dal"][k] for r in runs])
        tek_dal.append({"Model": k, "Dengeli doğruluk (%)": ort_std(v.balanced_accuracy),
                        "Kusur duyarlılığı (%)": ort_std(v.defect_recall),
                        "Sağlam duyarlılığı (%)": ort_std(v.healthy_recall),
                        "ROC-AUC": f"{v.roc_auc.mean():.3f} ± {v.roc_auc.std(ddof=0):.3f}"})
    pd.DataFrame(tek_dal).to_csv(tab_dir / "tek_dallar.csv", index=False, encoding="utf-8-sig")

    hipotezler = [
        hipotez(df, "A", "C", "balanced_accuracy"),            # H1
        hipotez(df, "A", "B", "fn", buyuk_iyi=False),          # H2 Swin
        hipotez(df, "C", "D", "fn", buyuk_iyi=False),          # H2 DINOv2
        hipotez(df, "A", "B", "balanced_accuracy"),
        hipotez(df, "C", "D", "balanced_accuracy"),
        hipotez(df, "A", "D", "balanced_accuracy"),
    ]
    mcn = [mcnemar(runs, "A", "C"), mcnemar(runs, "A", "B"), mcnemar(runs, "C", "D"), mcnemar(runs, "A", "D")]
    gk = gorunum_katkisi(runs)
    gk.to_csv(tab_dir / "tta_bilesenleri.csv", index=False)
    at = alt_tur(runs)
    at.to_csv(tab_dir / "alt_tur_duyarlilik.csv", encoding="utf-8-sig")

    hiz = None
    if args.hiz or not (tab_dir / "hiz.csv").exists():
        hiz, _, _ = hiz_olc()
        hiz.to_csv(tab_dir / "hiz.csv", index=False)
    else:
        hiz = pd.read_csv(tab_dir / "hiz.csv")

    ozet = {
        "bolmeler": seeds,
        "karsilastirma": karsi.to_dict(orient="records"),
        "ablation": abl.to_dict(orient="records"),
        "ham": {k: {m: list(map(float, v)) for m, v in t.items()} for k, t in tab.items()},
        "tekrar_fark_ens": float(tekrar[tekrar.model == "ens_avg_bce_frozen"].fark.mean()),
        "tekrar_bolme": tekrar.to_dict(orient="records"),
        "tek_dal": tek_dal,
        "hipotezler": hipotezler,
        "mcnemar": mcn,
        "tta_bilesen": gk.groupby(["omurga", "gorunumler"]).balanced_accuracy.agg(["mean", "std"]).reset_index().to_dict(orient="records"),
        "alt_tur": at.reset_index().to_dict(orient="records"),
        "hiz": hiz.to_dict(orient="records") if hiz is not None else None,
        "egitim_suresi_dk": {k: float(np.mean([r["egitim"][k]["egitim_suresi_dk"] for r in runs])) for k in ("cnn", "swin", "dinov2")},
        "secilen_epok": {k: [r["egitim"][k]["val_epoch"] for r in runs] for k in ("cnn", "swin", "dinov2")},
    }
    (ortak.RESULTS_DIR / "ozet.json").write_text(json.dumps(ozet, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

    # Grafikler
    sekil_veri_dagilimi()
    sekil_egitim_egrileri(runs)
    sekil_karsilastirma(tab)
    sekil_ablation(df)
    sekil_roc(runs)
    sekil_karmasiklik(runs)
    sekil_alt_tur(at)
    sekil_gorunum(gk)
    if hiz is not None:
        sekil_hiz(hiz, df)

    pd.set_option("display.width", 200)
    print(karsi.to_string(index=False))
    print()
    print(abl.to_string(index=False))
    print()
    print(tekrar.groupby("model")[["makale", "bizim", "fark"]].mean().round(4))
    for h in hipotezler:
        print(h["karsilastirma"], h["metrik"], "ort fark", round(h["ort_fark"], 4), "std", round(h["std_fark"], 4),
              f"{h['lehte_bolme']}/5 lehte", "DESTEK" if h["destekleniyor"] else "destek yok")
    for m in mcn:
        print("McNemar", m["karsilastirma"], {k: v for k, v in m.items() if k not in ("bolmeler", "karsilastirma")})
    print(at.round(3))
    if hiz is not None:
        print(hiz.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
