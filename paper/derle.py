"""
Makalenin Türkçe (tr/) ve İngilizce (en/) sürümlerini derler ve LMS için zip hazırlar.

Her sürüm klasörüne results/figures/ ve docs/oneri/sekiller/ altındaki grafikler
ile refs.bib kopyalanır; ardından pdflatex -> bibtex -> pdflatex x2 çalıştırılır.

Kullanım (repo kökünden):  python paper/derle.py [tr] [en] [--zip]
Gerekenler: pdflatex ve bibtex (MiKTeX veya TeX Live), elsarticle sınıfı.
"""

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
SEKILLER = [REPO / "results" / "figures", REPO / "docs" / "oneri" / "sekiller"]
PDF_ADI = {"tr": "KA-FA_1500_Makale_TR.pdf", "en": "KA-FA_1500_Paper_EN.pdf"}


def hazirla(surum):
    d = PAPER / surum
    fig = d / "figures"
    fig.mkdir(exist_ok=True)
    for kaynak in SEKILLER:
        for f in kaynak.glob("*.png"):
            shutil.copy2(f, fig / f.name)
    shutil.copy2(PAPER / "refs.bib", d / "refs.bib")
    return d


def calistir(komut, d):
    r = subprocess.run(komut, cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout


def derle(surum):
    d = hazirla(surum)
    for komut in (["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
                  ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                  ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
        kod, cikti = calistir(komut, d)
    log = (d / "main.log").read_text(encoding="utf-8", errors="replace")
    uyarilar = [s for s in log.splitlines() if "undefined" in s.lower() or s.startswith("!")]
    shutil.copy2(d / "main.pdf", PAPER / PDF_ADI[surum])
    print(f"{surum}: {PAPER / PDF_ADI[surum]}  (uyarı/hata satırı: {len(uyarilar)})")
    for u in uyarilar[:15]:
        print("   ", u)


def zip_yap():
    hedef = PAPER / "KA-FA_1500_LaTeX_kaynaklari.zip"
    with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
        for surum in ("tr", "en"):
            for f in (PAPER / surum).rglob("*"):
                if f.is_file() and f.suffix in {".tex", ".bib", ".png", ".bst", ".cls"}:
                    z.write(f, f.relative_to(PAPER))
    print("Zip:", hedef)


if __name__ == "__main__":
    surumler = [a for a in sys.argv[1:] if a in ("tr", "en")] or ["tr", "en"]
    for s in surumler:
        derle(s)
    if "--zip" in sys.argv:
        zip_yap()
