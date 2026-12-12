"""
İngilizce makale için akış şeması ve örnek görüntü şekilleri.

Türkçe sürümleri Ödev 1'de hazırlanmıştır (docs/oneri/sekiller/). Bu betik aynı
içeriğin İngilizce karşılıklarını results/figures/en/ altına üretir.

Kullanım: python src/ek_sekiller.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

import ortak  # noqa: E402

HEDEF = ortak.FIG_DIR / "en"
MAVI, KREM, CIZGI = "#e8edf4", "#f3e9d9", "#2c4a6b"


def kutu(ax, x, y, w, h, metin, renk=MAVI):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=renk, ec=CIZGI, lw=1.4))
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", fontsize=8.5)


def ok(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=CIZGI, lw=1.3))


def akis_semasi():
    fig, ax = plt.subplots(figsize=(10, 6.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 10)
    ax.axis("off")
    kutu(ax, 0.3, 8.2, 4, 1.4, "Zenodo dataset\n799 hazelnut kernel X-rays\n224×224, grayscale")
    kutu(ax, 5.4, 8.2, 4.2, 1.4, "Group-wise split (sample_id)\n70% / 15% / 15%\n5 split seeds")
    kutu(ax, 10.6, 8.2, 4.1, 1.4, "Labels: healthy (153)\ndefective (646)\nexpert-reassessed")
    ok(ax, 4.4, 8.9, 5.3, 8.9)
    ok(ax, 9.7, 8.9, 10.5, 8.9)
    kutu(ax, 0.6, 5.2, 5.2, 1.8, "Branch 1: small CNN\n(~0.42 M parameters, BCE loss)\ntrained; horizontal/vertical flips in training")
    kutu(ax, 7.5, 5.2, 7.0, 1.8, "Branch 2: frozen backbone\nA, B: Swin-T (ImageNet, supervised pre-training)\nC, D: DINOv2 ViT-S/14 (self-supervised) + linear layer", KREM)
    ok(ax, 7.4, 8.1, 3.3, 7.1)
    ok(ax, 7.6, 8.1, 11, 7.1)
    kutu(ax, 0.6, 2.5, 4.1, 1.4, "Probability averaging\n(CNN + backbone)")
    kutu(ax, 5.6, 2.5, 4.1, 1.4, "TTA (B and D only)\noriginal + horizontal + vertical\nflip averaging", KREM)
    kutu(ax, 10.6, 2.5, 4.0, 1.4, "Threshold selection\n(on validation set,\n0.10 - 0.90)")
    ok(ax, 3.2, 5.1, 2.7, 4.0)
    ok(ax, 11, 5.1, 2.9, 4.0)
    ok(ax, 4.8, 3.2, 5.5, 3.2)
    ok(ax, 9.8, 3.2, 10.5, 3.2)
    kutu(ax, 0.3, 0.1, 4.6, 1.4, "Decision: healthy / defective\nBalanced accuracy, defect and healthy\nrecall, FN/FP, ROC-AUC")
    kutu(ax, 5.4, 0.1, 4.2, 1.4, "Grad-CAM heat map\n(where the model looks)", KREM)
    kutu(ax, 10.3, 0.1, 4.4, 1.4, "Gradio prototype\n(upload image: decision,\nprobability, heat map)", KREM)
    for x in (2.6, 7.5, 12.5):
        ok(ax, 12.6, 2.4, x, 1.6)
    fig.savefig(HEDEF / "sekil1_akis_semasi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def ornek_goruntuler():
    df = ortak.load_dataset(dataset_path=ortak.REASSESSED_CSV)
    sira = [("healthy", "Healthy"), ("cimiciato", "Stink bug damage"), ("oleata", "Rancidity"),
            ("avariato", "Hidden rot"), ("rotten", "Rotten")]
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
    for j, (k, ad) in enumerate(sira):
        alt = df[df.simplified_label == k]
        for i, (_, row) in enumerate(alt.sample(2, random_state=0).iterrows()):
            axes[i, j].imshow(Image.open(ortak.IMAGES / row.nut_path), cmap="gray", vmin=0, vmax=255)
            axes[i, j].axis("off")
        axes[0, j].set_title(f"{ad}\n(n = {len(alt)})", fontsize=9)
    fig.tight_layout()
    fig.savefig(HEDEF / "sekil2_ornek_goruntuler.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    HEDEF.mkdir(parents=True, exist_ok=True)
    akis_semasi()
    ornek_goruntuler()
    print("Şekiller:", HEDEF)
