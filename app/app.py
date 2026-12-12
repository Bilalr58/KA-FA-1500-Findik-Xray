"""
İP4 - Çalışan prototip (Gradio).

Kullanıcı bir fındık içi X-ray görüntüsü yükler; arayüz önerilen yöntemle
(yapılandırma D: CNN + dondurulmuş DINOv2, olasılık ortalaması, yatay/dikey
çevirme TTA) sağlam/kusurlu kararını, kusur olasılığını ve Grad-CAM ısı
haritalarını gösterir.

Karar eşiği, kullanılan bölmenin doğrulama kümesinde seçilen eşiktir
(results/runs/seed_<s>.json).

Çalıştırma (repo kökünden):
  python app/app.py              # http://127.0.0.1:7860
  python app/app.py --cpu        # GPU olmadan
"""

import argparse
import json
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42, help="Kullanılacak bölmenin modelleri")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--port", type=int, default=7860)
ARGS, _ = ap.parse_known_args()

import gradcam  # noqa: E402
import ortak  # noqa: E402
from tta import DONUSUMLER  # noqa: E402

if ARGS.cpu:
    gradcam.DEVICE = torch.device("cpu")
DEVICE = gradcam.DEVICE

RUN = json.loads((ortak.RESULTS_DIR / "runs" / f"seed_{ARGS.seed}.json").read_text(encoding="utf-8"))
ESIK = RUN["yapilandirmalar"]["D"]["threshold"]
MODELLER = gradcam.modelleri_yukle(ARGS.seed)
ORNEKLER = sorted(str(p) for p in (KOK / "app" / "ornekler").glob("*.png"))


@torch.no_grad()
def tta_olasilik(model, x):
    return float(torch.stack([torch.sigmoid(model(f(x))) for f in DONUSUMLER.values()]).mean())


def tahmin_et(goruntu):
    if goruntu is None:
        return "Bir görüntü yükleyin.", None, None, None, ""
    pil = Image.fromarray(goruntu) if isinstance(goruntu, np.ndarray) else goruntu
    pil = pil.convert("L").resize((224, 224))

    t0 = time.perf_counter()
    p_cnn = tta_olasilik(MODELLER["cnn"], gradcam.goruntu_tensoru(pil, "cnn").to(DEVICE))
    p_dino = tta_olasilik(MODELLER["dinov2"], gradcam.goruntu_tensoru(pil, "dinov2").to(DEVICE))
    p = (p_cnn + p_dino) / 2
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    sure_tahmin = (time.perf_counter() - t0) * 1000

    kusurlu = p >= ESIK
    karar = "KUSURLU" if kusurlu else "SAĞLAM"

    t1 = time.perf_counter()
    h_dino, _ = gradcam.isi_haritasi(MODELLER["dinov2"], "dinov2", pil, sinif=int(kusurlu))
    h_cnn, _ = gradcam.isi_haritasi(MODELLER["cnn"], "cnn", pil, sinif=int(kusurlu))
    sure_cam = (time.perf_counter() - t1) * 1000
    maske = gradcam.siluet_maskesi(pil)

    olasiliklar = {"Kusurlu": p, "Sağlam": 1 - p}
    bilgi = (
        f"### Karar: **{karar}**\n"
        f"- Kusur olasılığı (CNN + DINOv2, TTA): **{p:.3f}**  ·  karar eşiği: {ESIK:.2f}\n"
        f"- Dallar: CNN = {p_cnn:.3f}, DINOv2 = {p_dino:.3f}\n"
        f"- Isı haritası enerjisinin fındık içindeki payı: DINOv2 %{100 * gradcam.siluet_ici_enerji(h_dino, maske):.0f}, "
        f"CNN %{100 * gradcam.siluet_ici_enerji(h_cnn, maske):.0f} (fındığın alan payı %{100 * maske.mean():.0f})\n"
        f"- Süre: tahmin {sure_tahmin:.0f} ms, ısı haritaları {sure_cam:.0f} ms ({DEVICE.type.upper()})"
    )
    return bilgi, olasiliklar, gradcam.bindir(pil, h_dino), gradcam.bindir(pil, h_cnn), ""


with gr.Blocks(title="Fındık X-ray Kusur Tespiti · KA-FA 1500") as demo:
    gr.Markdown(
        "# Fındık İçi X-ray Kusur Tespiti\n"
        "X-ray görüntüsünü yükleyin: model fındık içinin **sağlam** mı **kusurlu** mu olduğunu tahmin eder "
        "ve kararında görüntünün hangi bölgelerine baktığını **Grad-CAM** ısı haritasıyla gösterir.  \n"
        "Yöntem: küçük CNN + dondurulmuş DINOv2 ViT-S/14, olasılık ortalaması, test zamanı çevirme çoğaltması "
        "(Takım KA-FA 1500 · Görüntü İşleme · SUBÜ)."
    )
    with gr.Row():
        with gr.Column(scale=1):
            giris = gr.Image(label="Fındık içi X-ray görüntüsü", type="numpy", image_mode="L", height=300)
            buton = gr.Button("Analiz et", variant="primary")
            if ORNEKLER:
                gr.Examples(ORNEKLER, inputs=giris, label="Örnek görüntüler (test kümesinden)")
        with gr.Column(scale=1):
            bilgi = gr.Markdown()
            olasilik = gr.Label(label="Olasılık", num_top_classes=2)
            with gr.Row():
                cam_dino = gr.Image(label="Grad-CAM · DINOv2 dalı", height=224)
                cam_cnn = gr.Image(label="Grad-CAM · CNN dalı", height=224)
            hata = gr.Markdown()
    gr.Markdown(
        "<small>Veri: Sportelli vd. (2026), Zenodo 10.5281/zenodo.21739932, CC BY 4.0. "
        "Bu prototip bir araştırma demosudur; gıda güvenliği kararı için tek başına kullanılmamalıdır.</small>"
    )
    buton.click(tahmin_et, inputs=giris, outputs=[bilgi, olasilik, cam_dino, cam_cnn, hata])
    giris.upload(tahmin_et, inputs=giris, outputs=[bilgi, olasilik, cam_dino, cam_cnn, hata])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=ARGS.port)
