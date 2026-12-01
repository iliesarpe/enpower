"""Draw the ENPOWER logo: the votes of the toy ensemble of the README, with the base
classifiers sized by their Banzhaf values, around the symbols of the two indices.

The 8 data points of cpp/examples/toy.txt sit on a ring and the 5 base classifiers
inside it, on a gold pentagon (the ensemble). A classifier is joined to a data point,
by a faint line, if it votes the true label of that point. The radius of a classifier grows
with its Banzhaf value, computed by `cpp/solver banzhaf` on the same file. In the
centre: beta (Banzhaf) and phi (Shapley).

Writes docs/logo-light.svg and docs/logo-dark.svg (for GitHub's light and dark
themes). Usage (from the repository root, after `make -C cpp`):
    python docs/make_logo.py
"""
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "cpp" / "examples" / "toy.txt"
SOLVER = ROOT / "cpp" / "solver"

C, RING, INNER = 256, 200, 128   # centre, radius of the data-point ring and of the classifiers
EDGE_OPACITY = 0.18              # the votes are a faint texture; 0 drops them altogether

THEMES = {
    "light": {"disc": "#f7f3ea", "edge": "#1b2b4b", "gold": "#b08d57", "ink": "#1b2b4b",
              "phi": "#9a7642"},
    "dark": {"disc": "#1b2b4b", "edge": "#f3efe6", "gold": "#c3a46e", "ink": "#f3efe6",
             "phi": "#c3a46e"},
}


def read_votes():
    lines = TOY.read_text().split("\n")
    _, models, _ = map(int, lines[0].split())
    rows = [list(map(int, line.split())) for line in lines[1:] if line.strip()]
    correct = [[row[1 + m] == row[0] for row in rows] for m in range(models)]
    return len(rows), models, correct


def banzhaf():
    out = subprocess.run([str(SOLVER), "banzhaf", "--input", str(TOY)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)["values"]


def polar(radius, angle):
    return C + radius * math.cos(angle), C + radius * math.sin(angle)


def logo_svg(points, models, correct, values, c):
    pts = [polar(RING, -math.pi / 2 + math.pi / points + 2 * math.pi * i / points)
           for i in range(points)]
    mods = [polar(INNER, -math.pi / 2 + 2 * math.pi * m / models) for m in range(models)]
    lo, hi = min(values), max(values)
    radii = [9 + 11 * (v - lo) / (hi - lo) for v in values]
    parts = [f'<circle cx="{C}" cy="{C}" r="244" fill="{c["disc"]}"/>',
             f'<circle cx="{C}" cy="{C}" r="240" fill="none" stroke="{c["gold"]}" '
             f'stroke-width="8"/>']
    if EDGE_OPACITY > 0:
        for m, (mx, my) in enumerate(mods):
            for i, (px, py) in enumerate(pts):
                if correct[m][i]:
                    parts.append(f'<line x1="{mx:.1f}" y1="{my:.1f}" x2="{px:.1f}" '
                                 f'y2="{py:.1f}" stroke="{c["edge"]}" '
                                 f'stroke-opacity="{EDGE_OPACITY}" stroke-width="2"/>')
    parts.append(f'<circle cx="{C}" cy="{C}" r="{RING}" fill="none" stroke="{c["gold"]}" '
                 f'stroke-width="2.5"/>')
    ens = " ".join(f"{x:.1f},{y:.1f}" for x, y in mods)
    parts.append(f'<polygon points="{ens}" fill="none" stroke="{c["gold"]}" stroke-width="4" '
                 f'stroke-linejoin="round"/>')
    for x, y in pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{c["edge"]}"/>')
    for (x, y), r in zip(mods, radii):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{c["gold"]}" '
                     f'stroke="{c["disc"]}" stroke-width="4"/>')
    font = ('font-family="Georgia, \'Times New Roman\', \'DejaVu Serif\', serif" '
            'font-style="italic" font-size="112" text-anchor="middle"')
    parts.append(f'<text x="{C - 36}" y="{C + 36}" fill="{c["ink"]}" {font}>&#946;</text>')
    parts.append(f'<text x="{C + 38}" y="{C + 36}" fill="{c["phi"]}" {font}>&#981;</text>')
    body = "\n  ".join(parts)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" '
            f'height="512">\n  <title>ENPOWER</title>\n  {body}\n</svg>\n')


def main():
    points, models, correct = read_votes()
    values = banzhaf()
    print(f"{points} data points, {models} base classifiers, Banzhaf values {values}")
    for name, colors in THEMES.items():
        out = ROOT / "docs" / f"logo-{name}.svg"
        out.write_text(logo_svg(points, models, correct, values, colors))
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
