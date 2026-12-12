"""
İP1 + İP2 - Tekrarlama ve ablation deneyleri (4 yapılandırma x 5 bölme).

Her bölme (split seed) için üç dal eğitilir:
  cnn    : yazarların küçük CNN'i (gri görüntü, BCE)
  swin   : dondurulmuş Swin-T + doğrusal katman (yazarların tarifi)
  dinov2 : dondurulmuş DINOv2 ViT-S/14 + doğrusal katman (önerilen omurga)

Her dalın doğrulama ve test kümesindeki olasılıkları üç görünüm için
(orijinal, yatay çevirme, dikey çevirme) kaydedilir. Yapılandırmalar bu
olasılıklardan kurulur:

  A = (cnn + swin) / 2                 , TTA yok   -> temel yöntem (makaledeki ens_avg_bce_frozen)
  B = (cnn + swin) / 2                 , TTA var
  C = (cnn + dinov2) / 2               , TTA yok
  D = (cnn + dinov2) / 2               , TTA var   -> önerilen yöntem

Karar eşiği her yapılandırma için doğrulama kümesinde (0,10-0,90, adım 0,02)
dengeli doğruluğu en yüksek yapan değer olarak seçilir (yazarlarla aynı kural).

Çıktılar:
  results/runs/seed_<s>.json   : metrikler, eğitim geçmişi, örnek bazlı olasılıklar
  models/seed_<s>/*.pt         : CNN ağırlıkları, Swin ve DINOv2 doğrusal katmanları

Kullanım:
  python src/deneyler.py                 # 5 bölmenin hepsi (biten bölmeler atlanır)
  python src/deneyler.py --seeds 42      # tek bölme
"""

import argparse
import json
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import ortak
from egitim import egit_cnn, egit_dinov2, egit_swin
from tta import olasiliklar

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GORUNUMLER = ("orijinal", "yatay", "dikey")
YAPILANDIRMALAR = {
    "A": ("swin", False),
    "B": ("swin", True),
    "C": ("dinov2", False),
    "D": ("dinov2", True),
}


def dal_olasiliklari(model, val_loader, test_loader):
    """Her görünüm için ayrı olasılıklar: {'val': {gorunum: [...]}, 'test': {...}}."""
    cikti = {"val": {}, "test": {}}
    for gorunum in GORUNUMLER:
        for ad, loader in (("val", val_loader), ("test", test_loader)):
            p, y = olasiliklar(model, loader, DEVICE, tta=True, donusumler=(gorunum,))
            cikti[ad][gorunum] = p
            cikti[ad]["y"] = y
    return cikti


def dal_ortalamasi(dal, kume, tta):
    if tta:
        return np.mean([dal[kume][g] for g in GORUNUMLER], axis=0)
    return dal[kume]["orijinal"]


def yapilandirma_sonucu(dallar, omurga, tta):
    val = (dal_ortalamasi(dallar["cnn"], "val", tta) + dal_ortalamasi(dallar[omurga], "val", tta)) / 2
    test = (dal_ortalamasi(dallar["cnn"], "test", tta) + dal_ortalamasi(dallar[omurga], "test", tta)) / 2
    yv, yt = dallar["cnn"]["val"]["y"], dallar["cnn"]["test"]["y"]
    t, _ = ortak.find_best_threshold(val, yv)
    m = ortak.eval_binary(test, yt, t)
    m["roc_auc"] = float(roc_auc_score(yt, test))
    return m, test


def tek_dal_sonucu(dal, tta):
    val, test = dal_ortalamasi(dal, "val", tta), dal_ortalamasi(dal, "test", tta)
    t, _ = ortak.find_best_threshold(val, dal["val"]["y"])
    m = ortak.eval_binary(test, dal["test"]["y"], t)
    m["roc_auc"] = float(roc_auc_score(dal["test"]["y"], test))
    return m


def bir_bolme(seed):
    df = ortak.bolmeli_veri(seed, "reassessed")
    (train_g, val_g, test_g), (train_r, val_r, test_r) = ortak.yukleyiciler(df)
    test_df = df[df["split"] == "test"]

    model_dir = ortak.MODELS_DIR / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)

    dallar, egitim_bilgisi = {}, {}
    for ad, fn, (tr, va, te) in (
        ("cnn", egit_cnn, (train_g, val_g, test_g)),
        ("swin", egit_swin, (train_r, val_r, test_r)),
        ("dinov2", egit_dinov2, (train_r, val_r, test_r)),
    ):
        t0 = time.time()
        model, bilgi = fn(tr, va, DEVICE)
        sure = (time.time() - t0) / 60
        dallar[ad] = dal_olasiliklari(model, va, te)
        egitim_bilgisi[ad] = {
            "val_balacc": bilgi["balanced_accuracy"], "val_epoch": bilgi["epoch"],
            "egitim_suresi_dk": sure, "history": bilgi["history"],
        }
        # Kaydet: CNN tamamı; omurgalı modellerde yalnızca eğitilen doğrusal katman
        if ad == "cnn":
            torch.save(model.state_dict(), model_dir / "cnn.pt")
        else:
            torch.save(model.head.state_dict(), model_dir / f"{ad}_head.pt")
        print(f"  [seed {seed}] {ad:<7} val={bilgi['balanced_accuracy']:.3f} "
              f"epok={bilgi['epoch']} sure={sure:.1f} dk")
        del model
        torch.cuda.empty_cache()

    sonuc = {"split_seed": seed, "zaman": datetime.now().isoformat(timespec="seconds"),
             "train_size": int((df.split == "train").sum()),
             "val_size": int((df.split == "val").sum()),
             "test_size": int(len(test_df)),
             "egitim": egitim_bilgisi, "yapilandirmalar": {}, "tek_dal": {}, "test_olasiliklari": {}}

    for ad, (omurga, tta) in YAPILANDIRMALAR.items():
        m, p = yapilandirma_sonucu(dallar, omurga, tta)
        sonuc["yapilandirmalar"][ad] = m
        sonuc["test_olasiliklari"][ad] = p.tolist()
        print(f"  [seed {seed}] {ad}: dengeli doğruluk={m['balanced_accuracy']:.4f} "
              f"FN={m['fn']} FP={m['fp']} AUC={m['roc_auc']:.3f}")

    for ad in ("cnn", "swin", "dinov2"):
        for tta in (False, True):
            sonuc["tek_dal"][f"{ad}{'_tta' if tta else ''}"] = tek_dal_sonucu(dallar[ad], tta)

    # Ham görünüm olasılıkları (yatay/dikey katkısını ayrı ölçmek için)
    sonuc["gorunum_olasiliklari"] = {
        ad: {k: {g: dallar[ad][k][g].tolist() for g in GORUNUMLER}
             for k in ("val", "test")} for ad in dallar
    }
    sonuc["val_y"] = dallar["cnn"]["val"]["y"].tolist()
    sonuc["test_y"] = dallar["cnn"]["test"]["y"].tolist()
    sonuc["test_ornekleri"] = test_df[["sample_id", "nut_path", "true_label", "simplified_label"]] \
        .to_dict(orient="records")
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=ortak.SPLIT_SEEDS)
    ap.add_argument("--yeniden", action="store_true", help="Biten bölmeleri de yeniden çalıştır")
    args = ap.parse_args()

    out_dir = ortak.RESULTS_DIR / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cihaz: {DEVICE} {torch.cuda.get_device_name() if torch.cuda.is_available() else ''}")
    print(f"PyTorch {torch.__version__}")

    for seed in args.seeds:
        dosya = out_dir / f"seed_{seed}.json"
        if dosya.exists() and not args.yeniden:
            print(f"seed {seed} zaten var, atlanıyor")
            continue
        print(f"\n=== Bölme (split seed) {seed} ===")
        t0 = time.time()
        sonuc = bir_bolme(seed)
        sonuc["toplam_sure_dk"] = (time.time() - t0) / 60
        dosya.write_text(json.dumps(sonuc, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  kaydedildi: {dosya}  ({sonuc['toplam_sure_dk']:.1f} dk)")


if __name__ == "__main__":
    main()
