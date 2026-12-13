"""
Ödev 2 deney raporu (.docx): karşılaştırma tablosu, ablation sonuçları ve kısa yorum.

Tüm sayılar results/ozet.json ve results/tablolar/*.csv dosyalarından okunur;
elle sayı yazılmaz. Yorum metni docs/rapor_yorum.md dosyasından alınır.

Kullanım: python src/rapor_olustur.py
Çıktı  : docs/odev2/Odev2_Deney_Raporu_KA-FA_1500.docx
"""

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import ortak

CIKTI = ortak.REPO / "docs" / "odev2" / "Odev2_Deney_Raporu_KA-FA_1500.docx"
TAB = ortak.RESULTS_DIR / "tablolar"
FIG = ortak.FIG_DIR
GITHUB = "https://github.com/Bilalr58/KA-FA-1500-Findik-Xray"
VIDEO = "https://drive.google.com/drive/folders/1mNoFrV-3UNM1kW6ZEaE9o2VYm89nVVJi"
DAL_ADI = {"cnn": "CNN", "cnn_tta": "CNN + TTA", "swin": "Swin-T (dondurulmuş)", "swin_tta": "Swin-T + TTA",
           "dinov2": "DINOv2 (dondurulmuş)", "dinov2_tta": "DINOv2 + TTA"}


def hucre_rengi(hucre, renk):
    tcPr = hucre._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), renk)
    tcPr.append(shd)


def tablo(doc, df, baslik=None, vurgu_satir=None):
    if baslik:
        p = doc.add_paragraph()
        r = p.add_run(baslik)
        r.bold = True
        r.font.size = Pt(9)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        h = t.rows[0].cells[i]
        h.text = str(c)
        h.paragraphs[0].runs[0].bold = True
        h.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
        hucre_rengi(h, "1F3864")
    for j, (_, row) in enumerate(df.iterrows()):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = re.sub(r"(\d)\.(\d)", r"\1,\2", str(v))  # Türkçe ondalık virgül
            if vurgu_satir is not None and j == vurgu_satir:
                cells[i].paragraphs[0].runs[0].bold = True
                hucre_rengi(cells[i], "E2EFDA")
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    r.font.size = Pt(8.5)
    doc.add_paragraph()
    return t


def sekil(doc, dosya, alt, genislik=15):
    if not (FIG / dosya).exists():
        return
    doc.add_picture(str(FIG / dosya), width=Cm(genislik))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(alt)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(8.5)


def main():
    oz = json.loads((ortak.RESULTS_DIR / "ozet.json").read_text(encoding="utf-8"))
    yorum = (ortak.REPO / "docs" / "rapor_yorum.md").read_text(encoding="utf-8")

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2)
        s.top_margin = s.bottom_margin = Cm(1.8)

    h = doc.add_heading("Ödev 2 - Deneyler ve Çalışan Prototip", level=0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("X-ray Görüntülerinden Fındık İçi Kusurlarının Öz-Denetimli Temel Model (DINOv2) ile "
              "Sınıflandırılması ve Model Kararlarının Grad-CAM ile Açıklanması").bold = True
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Takım KA-FA 1500 · Yusuf Arı (23010903030) · Bilal Kuruçay (23010903084) · "
              "Hazal Küçükyeğen (23010903100) · Bulut Yüksel (23010903088)\n"
              "Danışman: Dr. Öğr. Üyesi Emin Güney · Sakarya Uygulamalı Bilimler Üniversitesi, "
              "Bilgisayar Mühendisliği").font.size = Pt(9)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(f"GitHub: {GITHUB}\nDemo videosu: {VIDEO}").font.size = Pt(9)

    for blok in yorum.split("\n## "):
        satirlar = blok.strip().splitlines()
        if not satirlar:
            continue
        if satirlar[0].startswith("# "):  # dosyanın kendi başlığı (açıklama), rapora girmez
            continue
        baslik = satirlar[0].lstrip("# ").strip()
        govde = "\n".join(satirlar[1:]).strip()
        if baslik.startswith("[TABLO:") or baslik.startswith("[ŞEKİL:"):
            continue
        doc.add_heading(baslik, level=1)
        for par in govde.split("\n\n"):
            par = par.strip()
            if not par:
                continue
            if par.startswith("[TABLO:karsilastirma]"):
                tablo(doc, pd.read_csv(TAB / "karsilastirma.csv", encoding="utf-8-sig"),
                      "Tablo 1. Karşılaştırma: makalenin sonucu, bizim tekrarımız ve geliştirilmiş yöntem "
                      "(yeniden değerlendirilmiş etiketler, 5 grup bazlı bölme, ortalama ± std)", vurgu_satir=2)
            elif par.startswith("[TABLO:ablation]"):
                tablo(doc, pd.read_csv(TAB / "ablation.csv", encoding="utf-8-sig"),
                      "Tablo 2. Ablation: 4 yapılandırma × 5 bölme = 20 deney (ortalama ± std)", vurgu_satir=3)
            elif par.startswith("[TABLO:tek_dal]"):
                td = pd.read_csv(TAB / "tek_dallar.csv", encoding="utf-8-sig")
                td["Model"] = td["Model"].map(DAL_ADI).fillna(td["Model"])
                tablo(doc, td,
                      "Tablo 3. Tek dalların sonuçları (topluluk olmadan, ortalama ± std)")
            elif par.startswith("[ŞEKİL:"):
                ad, alt = par[len("[ŞEKİL:"):].split("]", 1)
                sekil(doc, ad.strip(), alt.strip())
            elif par.startswith("- "):
                for madde in par.splitlines():
                    doc.add_paragraph(madde[2:].strip(), style="List Bullet")
            else:
                doc.add_paragraph(par.replace("\n", " "))

    ozellik = doc.core_properties
    ozellik.author = "KA-FA 1500"
    ozellik.last_modified_by = "KA-FA 1500"
    ozellik.title = "Ödev 2 Deney Raporu"
    ozellik.comments = ""
    ozellik.created = ozellik.modified = datetime.now()

    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    doc.save(CIKTI)
    print("Rapor:", CIKTI)


if __name__ == "__main__":
    main()
