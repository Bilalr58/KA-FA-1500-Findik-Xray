"""
İP1 - Veri setinin indirilmesi ve bütünlük kontrolü.

Sportelli vd. (2026) Zenodo paketini (DOI 10.5281/zenodo.21739932, CC BY 4.0;
kod MIT) indirir, data/raw/ altına açar ve şunları kontrol eder:
  - 799 PNG görüntünün tamamı mevcut mu
  - iki etiket dosyasındaki sağlam/kusurlu dağılımı (ilk: 138/661, yeniden: 153/646)
  - etiketi değişen 15 fındık

Veri repoya yüklenmez (.gitignore: data/).

Kullanım: python src/veri_indir.py
"""

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
URL = "https://zenodo.org/records/21739932/files/zenodo-hazelnut-xray-1.0.0.zip?download=1"
ZIP = REPO / "data" / "zenodo-hazelnut-xray-1.0.0.zip"
HEDEF = REPO / "data" / "raw"


def main():
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not ZIP.exists():
        print("İndiriliyor:", URL)
        urllib.request.urlretrieve(URL, ZIP)
    print(f"Arşiv: {ZIP.stat().st_size / 1e6:.1f} MB")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(HEDEF)

    kok = HEDEF / "zenodo-hazelnut-xray-1.0.0"
    pngler = list((kok / "data" / "images").rglob("*.png"))
    ilk = pd.read_csv(kok / "data" / "labels_initial.csv")
    yeni = pd.read_csv(kok / "data" / "labels_reassessed.csv")
    degisen = pd.read_csv(kok / "data" / "label_changes.csv")
    eksik = [p for p in yeni.image_path if not (kok / "data" / "images" / p).exists()]

    print(f"Görüntü sayısı: {len(pngler)} (beklenen 799)")
    print(f"Eksik görüntü: {len(eksik)}")
    print(f"İlk etiketler      sağlam/kusurlu: {(ilk.binary_label == 0).sum()}/{(ilk.binary_label == 1).sum()} (beklenen 138/661)")
    print(f"Yeniden değerlendirilmiş: {(yeni.binary_label == 0).sum()}/{(yeni.binary_label == 1).sum()} (beklenen 153/646)")
    print(f"Etiketi değişen fındık: {len(degisen)} (beklenen 15)")
    print(f"Tarama birimi (sample_id): {yeni.sample_id.nunique()} (beklenen 101)")
    assert len(pngler) == 799 and not eksik and len(degisen) == 15, "Veri paketi beklenenle uyuşmuyor"
    print("Veri paketi tamam.")


if __name__ == "__main__":
    main()
