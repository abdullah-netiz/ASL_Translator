"""Build an editable Word file (report.docx) from report.html with LibreOffice.

  python docs/report/make_docx.py

Word cannot import inline SVG or CSS grids, so a temporary copy of the HTML is prepared first:
the pipeline diagram is rendered to PNG (headless Chrome), every image is embedded (base64) with an explicit size,
side-by-side figures become one after another, and LibreOffice converts that copy to .docx.
"""
import base64, re, shutil, subprocess, tempfile
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
FULL_PX = 620                       # text width of an A4 page with 2 cm margins, in 96-dpi pixels


def svg_to_png(svg: str, out: Path):
    html = out.with_suffix(".html")
    html.write_text(f'<html><body style="margin:0;background:#fff">'
                    f'<div style="width:1520px">{svg.replace("width=\"100%\"", "width=\"1520\"")}</div></body></html>')
    subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                    f"--screenshot={out}", "--window-size=1520,310", f"file://{html}"], check=True, capture_output=True)


def main():
    s = (HERE / "report.html").read_text()
    tmp = Path(tempfile.mkdtemp())

    # 1) inline SVG diagram -> PNG image
    m = re.search(r"<svg.*?</svg>", s, flags=re.S)
    if m:
        png = tmp / "pipeline.png"; svg_to_png(m.group(0), png)
        s = s.replace(m.group(0), f'<img src="{png}" data-w="1.0">')

    # 2) side-by-side blocks -> sequential; remember which figures were half width
    s = re.sub(r'<div class="two">', '<div>', s)
    s = re.sub(r'<figure class="w80">\s*<img ', '<figure><img data-w="0.8" ', s)
    s = re.sub(r'<figure class="w90">\s*<img ', '<figure><img data-w="1.0" ', s)

    # 3) embed every image with an explicit size
    def embed(mm):
        tag = mm.group(0)
        src = re.search(r'src="([^"]+)"', tag).group(1)
        p = Path(src) if Path(src).is_absolute() else (HERE / src).resolve()
        if p.suffix == ".svg" or not p.exists():
            return ""
        frac = float(re.search(r'data-w="([\d.]+)"', tag).group(1)) if "data-w" in tag else 0.75
        w0, h0 = Image.open(p).size
        w = int(FULL_PX * frac); h = int(w * h0 / w0)
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{b64}" width="{w}" height="{h}">'
    s = re.sub(r"<img [^>]*>", embed, s)

    # code / equation blocks: keep line breaks
    s = re.sub(r'<div class="eq">(.*?)</div>', lambda m: '<p align="left" style="font-family: Courier New; font-size: 9pt; text-align: left">' + m.group(1).strip().replace("\n", "<br>") + "</p>", s, flags=re.S)

    # 4) figures and captions centred, simple page break after the cover
    s = s.replace("<figure", '<div align="center"').replace("</figure>", "</div>")
    s = s.replace('<div class="cap">', '<p class="cap" align="center">')
    s = re.sub(r'(<p class="cap" align="center">.*?)</div>', r"\1</p>", s, flags=re.S)
    s = s.replace("</table>\n</div>\n\n<!-- ====", '</table>\n</div>\n<p style="page-break-before: always"></p>\n<!-- ====', 1)
    for tag in ("section",):
        s = s.replace(f"<{tag}>", '<p style="page-break-before: always"></p>' if False else "<div>").replace(f"</{tag}>", "</div>")
    # borders on all tables for Word
    s = s.replace("<table>", '<table border="1" cellpadding="4" cellspacing="0" width="100%">')
    s = s.replace('<table class="meta">', '<table border="1" cellpadding="4" cellspacing="0" width="100%">')

    src = tmp / "report.html"; src.write_text(s)
    subprocess.run(["soffice", "--headless", "--infilter=HTML (StarWriter)", "--convert-to", "docx:MS Word 2007 XML",
                    "--outdir", str(tmp), str(src)], check=True, capture_output=True)
    shutil.copy(tmp / "report.docx", HERE / "report.docx")
    shutil.rmtree(tmp, ignore_errors=True)
    print("saved", HERE / "report.docx")


if __name__ == "__main__":
    main()
