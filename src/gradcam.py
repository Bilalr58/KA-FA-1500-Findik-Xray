"""
İP3 - Açıklanabilirlik: Grad-CAM ısı haritaları ve siluet içi enerji oranı.

Grad-CAM (Selvaraju vd., 2020), tahmin edilen sınıfın skorunun bir ara katmanın
özellik haritalarına göre gradyanını alır, kanal bazında ortalayıp ağırlık olarak
kullanır ve ağırlıklı toplamın ReLU'sunu ısı haritası olarak verir.

Hedef katmanlar:
  CNN    : son evrişim katmanı (features[12]), 28x28 harita
  Swin-T : son aşamanın çıkışındaki LayerNorm (model.norm), 7x7 harita, (B,H,W,C) -> (B,C,H,W)
  DINOv2 : son bloğun ilk LayerNorm'u (blocks[-1].norm1), 16x16 yama belirteçleri;
           CLS belirteci atılıp kalan 256 belirteç 16x16 haritaya dönüştürülür

İkili çıkışta hedef: tahmin "kusurlu" ise logit, "sağlam" ise -logit
(BinaryClassifierOutputTarget). Omurgalar dondurulmuş olduğundan gradyan akabilmesi
için açıklama sırasında parametrelerin requires_grad bayrağı geçici olarak açılır;
ağırlıklar değişmez.

Siluet içi enerji oranı: ısı haritası enerjisinin fındık silueti içinde kalan payı.
Rastgele bir harita için beklenen değer siluetin görüntüdeki alan payıdır; oranın
alan payından büyük olması modelin fındığın kendisine odaklandığını gösterir.

Kullanım:
  python src/gradcam.py                  # 5 bölmenin test kümeleri (637 görüntü) için analiz + şekiller
  python src/gradcam.py --sadece-sekil   # kayıtlı CSV'den yalnızca şekiller
"""

import json
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from scipy import ndimage

import ortak
from dil import ingilizce_kaydet
from dinov2_model import dinov2_reshape_transform, make_dinov2_frozen

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, VAL_TF_GRI = ortak.get_transforms(img_size=224, rgb=False, augment=False)
_, VAL_TF_RGB = ortak.get_transforms(img_size=224, rgb=True, augment=False)


def swin_reshape_transform(tensor):
    return tensor.permute(0, 3, 1, 2)


def modelleri_yukle(seed=42, pretrained=True):
    """Bir bölmenin eğitilmiş üç dalını yükler."""
    d = ortak.MODELS_DIR / f"seed_{seed}"
    cnn = ortak.make_cnn()
    cnn.load_state_dict(torch.load(d / "cnn.pt", map_location="cpu", weights_only=True))
    swin = ortak.make_swin_frozen()
    swin.head.load_state_dict(torch.load(d / "swin_head.pt", map_location="cpu", weights_only=True))
    dino = make_dinov2_frozen(pretrained=pretrained)
    dino.head.load_state_dict(torch.load(d / "dinov2_head.pt", map_location="cpu", weights_only=True))
    return {k: m.to(DEVICE).eval() for k, m in (("cnn", cnn), ("swin", swin), ("dinov2", dino))}


def cam_ayarlari(model, ad):
    if ad == "cnn":
        return [model.features[12]], None
    if ad == "swin":
        return [model.norm], swin_reshape_transform
    return [model.backbone.blocks[-1].norm1], dinov2_reshape_transform


@contextmanager
def gradyan_acik(model):
    eski = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(True)
    try:
        yield
    finally:
        for p, r in zip(model.parameters(), eski):
            p.requires_grad_(r)


def goruntu_tensoru(pil, ad):
    gri = pil.convert("L")
    if ad == "cnn":
        return VAL_TF_GRI(gri).unsqueeze(0)
    return VAL_TF_RGB(Image.merge("RGB", (gri, gri, gri))).unsqueeze(0)


def isi_haritasi(model, ad, pil, sinif=None):
    """224x224, [0,1] aralığında Grad-CAM haritası ve modelin olasılığı."""
    x = goruntu_tensoru(pil, ad).to(DEVICE)
    with torch.no_grad():
        p = float(torch.sigmoid(model(x)))
    if sinif is None:
        sinif = int(p >= 0.5)
    katmanlar, donusum = cam_ayarlari(model, ad)
    with gradyan_acik(model):
        with GradCAM(model=model, target_layers=katmanlar, reshape_transform=donusum) as cam:
            harita = cam(input_tensor=x, targets=[BinaryClassifierOutputTarget(sinif)])[0]
    return harita, p


def siluet_maskesi(pil):
    """Beyaz arka plan (≈254) üzerindeki koyu fındık silueti."""
    a = np.array(pil.convert("L").resize((224, 224)))
    m = a < 250
    m = ndimage.binary_opening(m, iterations=2)
    m = ndimage.binary_fill_holes(m)
    etiket, n = ndimage.label(m)
    if n > 1:
        boyut = ndimage.sum(m, etiket, range(1, n + 1))
        m = etiket == (np.argmax(boyut) + 1)
    return m


def siluet_ici_enerji(harita, maske):
    toplam = harita.sum()
    return float((harita * maske).sum() / toplam) if toplam > 0 else float("nan")


def bindir(pil, harita, alpha=0.45):
    """Isı haritasını gri görüntünün üzerine bindirir (RGB uint8)."""
    import matplotlib.cm as cm
    gri = np.array(pil.convert("L").resize((224, 224))).astype(np.float32) / 255
    renk = cm.jet(harita)[..., :3]
    return (np.clip((1 - alpha) * gri[..., None] + alpha * renk, 0, 1) * 255).astype(np.uint8)


def analiz(seeds=ortak.SPLIT_SEEDS):
    """Tüm test görüntüleri için siluet içi enerji oranları (her dal, her bölme)."""
    satirlar = []
    for seed in seeds:
        run = json.loads((ortak.RESULTS_DIR / "runs" / f"seed_{seed}.json").read_text(encoding="utf-8"))
        modeller = modelleri_yukle(seed)
        prob_d = run["test_olasiliklari"]["D"]
        esik_d = run["yapilandirmalar"]["D"]["threshold"]
        for i, ornek in enumerate(run["test_ornekleri"]):
            pil = Image.open(ortak.IMAGES / ornek["nut_path"])
            maske = siluet_maskesi(pil)
            y = int(run["test_y"][i])
            tahmin = int(prob_d[i] >= esik_d)
            satir = {"seed": seed, "nut_path": ornek["nut_path"], "fine": ornek["true_label"],
                     "coarse": ornek["simplified_label"], "y": y, "tahmin_D": tahmin,
                     "alan_payi": float(maske.mean())}
            for ad, model in modeller.items():
                # Karşılaştırılabilirlik için her dalda D'nin tahmin ettiği sınıf açıklanır
                harita, _ = isi_haritasi(model, ad, pil, sinif=tahmin)
                satir[f"enerji_{ad}"] = siluet_ici_enerji(harita, maske)
            satirlar.append(satir)
        print(f"seed {seed}: {len(run['test_ornekleri'])} görüntü")
        del modeller
        torch.cuda.empty_cache()
    return satirlar


TUR_ADI = {"healthy": "Sağlam", "cimiciato": "Kokarca böceği hasarı", "oleata": "Yağ acılaşması",
           "avariato": "Gizli çürük", "rotten": "Çürük"}


def ornek_sekli(seed=42, n_her_tur=3, dosya=None):
    """Doğru/yanlış sınıflandırılmış örnekler için CNN, Swin ve DINOv2 ısı haritaları."""
    import matplotlib.pyplot as plt
    run = json.loads((ortak.RESULTS_DIR / "runs" / f"seed_{seed}.json").read_text(encoding="utf-8"))
    modeller = modelleri_yukle(seed)
    prob, esik = run["test_olasiliklari"]["D"], run["yapilandirmalar"]["D"]["threshold"]
    turler = {"Doğru kusurlu (TP)": [], "Doğru sağlam (TN)": [], "Kaçırılan kusur (FN)": [], "Yanlış alarm (FP)": []}
    for i, o in enumerate(run["test_ornekleri"]):
        y, t = int(run["test_y"][i]), int(prob[i] >= esik)
        anahtar = ["Doğru sağlam (TN)", "Yanlış alarm (FP)", "Kaçırılan kusur (FN)", "Doğru kusurlu (TP)"][y * 2 + t]
        turler[anahtar].append((i, o))
    secim = [(tur, i, o) for tur, liste in turler.items() for i, o in liste[:n_her_tur]]
    fig, axes = plt.subplots(len(secim), 4, figsize=(8, 2.1 * len(secim)))
    for r, (tur, i, o) in enumerate(secim):
        pil = Image.open(ortak.IMAGES / o["nut_path"])
        t = int(prob[i] >= esik)
        axes[r, 0].imshow(pil, cmap="gray")
        axes[r, 0].set_title(f"{tur}\n{TUR_ADI[o['simplified_label']]} · p={prob[i]:.2f}", fontsize=7)
        for c, ad in enumerate(("cnn", "swin", "dinov2"), start=1):
            harita, _ = isi_haritasi(modeller[ad], ad, pil, sinif=t)
            axes[r, c].imshow(bindir(pil, harita))
            if r == 0:
                axes[r, c].set_title({"cnn": "CNN", "swin": "Swin-T", "dinov2": "DINOv2"}[ad], fontsize=8)
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    if dosya:
        fig.savefig(dosya, dpi=200, bbox_inches="tight")
        ingilizce_kaydet(fig, dosya, dpi=200, bbox_inches="tight")
    return fig


def enerji_sekli(df, dosya):
    """Siluet içi enerji oranlarının dal ve gerçek sınıfa göre dağılımı."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    dallar = [("cnn", "CNN"), ("swin", "Swin-T"), ("dinov2", "DINOv2")]
    veriler, konum, renk = [], [], []
    for i, (k, _) in enumerate(dallar):
        for j, (y, c) in enumerate(((0, "#27ae60"), (1, "#c0392b"))):
            veriler.append(df[df.y == y][f"enerji_{k}"].dropna().values)
            konum.append(i * 3 + j)
            renk.append(c)
    bp = ax.boxplot(veriler, positions=konum, widths=0.8, patch_artist=True, showfliers=False)
    for p, c in zip(bp["boxes"], renk):
        p.set_facecolor(c)
        p.set_alpha(0.6)
    ax.axhline(df.alan_payi.mean(), ls="--", c="k", lw=1)
    ax.text(7.6, df.alan_payi.mean() + 0.02, "siluetin alan payı", fontsize=7, ha="right")
    ax.set_xticks([0.5, 3.5, 6.5])
    ax.set_xticklabels([a for _, a in dallar])
    ax.set_ylabel("Siluet içi enerji oranı")
    ax.set_ylim(0, 1.02)
    from matplotlib.patches import Patch
    ax.legend([Patch(color="#27ae60", alpha=0.6), Patch(color="#c0392b", alpha=0.6)],
              ["Gerçek sınıf: sağlam", "Gerçek sınıf: kusurlu"], fontsize=7, loc="upper right")
    ax.set_title("Grad-CAM enerjisinin fındık silueti içindeki payı (5 bölme, test)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(dosya, dpi=220, bbox_inches="tight")
    ingilizce_kaydet(fig, dosya, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    import sys
    import pandas as pd
    ortak.FIG_DIR.mkdir(parents=True, exist_ok=True)
    csv = ortak.RESULTS_DIR / "gradcam_enerji.csv"
    if "--sadece-sekil" not in sys.argv:
        df = pd.DataFrame(analiz())
        df.to_csv(csv, index=False, encoding="utf-8")
    df = pd.read_csv(csv)
    print(df[["alan_payi", "enerji_cnn", "enerji_swin", "enerji_dinov2"]].describe().round(3))
    enerji_sekli(df, ortak.FIG_DIR / "gradcam_enerji.png")
    ornek_sekli(42, n_her_tur=2, dosya=ortak.FIG_DIR / "gradcam_ornekler.png")
    print("Şekiller:", ortak.FIG_DIR / "gradcam_enerji.png", ortak.FIG_DIR / "gradcam_ornekler.png")
