"""Draw the app icon (open-hand skeleton, ink on paper, vermilion fingertips) as SVG + PNG sizes.
Same hand geometry as the dashboard logo (app/static/js/fx.js). Writes app/static/favicon.svg, favicon-32.png,
apple-touch-icon.png (180) and icon-512.png (also used as the Streamlit page icon)."""
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "app/static"
W = [50, 90]
T = [[38, 82], [29, 73], [22, 64], [17, 56]]
F = [[[41, 60], [38, 44], [36, 33], [35, 24]], [[50, 58], [50, 40], [50, 28], [50, 18]],
     [[59, 60], [62, 44], [64, 33], [65, 25]], [[67, 65], [73, 52], [77, 44], [80, 37]]]
P = [W, *T, *[p for f in F for p in f]]
BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
         [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]]
TIPS = {4, 8, 12, 16, 20}
PAPER, INK, RED = "#f4ecdc", "#1f1b16", "#d9442b"
# fit the hand (x 17..80, y 18..90) into a 100x100 tile with margin, centred
def tx(p): return [(p[0] - 48.5) * 1.0 + 50, (p[1] - 54) * 1.0 + 52]
Q = [tx(p) for p in P]

svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">',
       f'<rect x="3" y="3" width="94" height="94" rx="22" fill="{PAPER}" stroke="{INK}" stroke-width="5"/>']
for a, b in BONES:
    svg.append(f'<line x1="{Q[a][0]:.1f}" y1="{Q[a][1]:.1f}" x2="{Q[b][0]:.1f}" y2="{Q[b][1]:.1f}" stroke="{INK}" stroke-width="4.6" stroke-linecap="round"/>')
for i, (x, y) in enumerate(Q):
    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5.2 if i in TIPS else 3.0}" fill="{RED if i in TIPS else INK}"/>')
svg.append("</svg>")
(OUT / "favicon.svg").write_text("\n".join(svg))

def png(size, path):
    S = 8 * size; k = S / 100
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([3 * k, 3 * k, 97 * k, 97 * k], radius=22 * k, fill=PAPER, outline=INK, width=round(5 * k))
    for a, b in BONES:
        d.line([Q[a][0] * k, Q[a][1] * k, Q[b][0] * k, Q[b][1] * k], fill=INK, width=round(4.6 * k))
        for x, y in (Q[a], Q[b]):
            r = 2.3 * k; d.ellipse([x * k - r, y * k - r, x * k + r, y * k + r], fill=INK)
    for i, (x, y) in enumerate(Q):
        r = (5.2 if i in TIPS else 3.0) * k
        d.ellipse([x * k - r, y * k - r, x * k + r, y * k + r], fill=RED if i in TIPS else INK)
    im.resize((size, size), Image.LANCZOS).save(path)

png(32, OUT / "favicon-32.png"); png(180, OUT / "apple-touch-icon.png"); png(512, OUT / "icon-512.png")
print("wrote", [p.name for p in OUT.glob("*icon*")])
