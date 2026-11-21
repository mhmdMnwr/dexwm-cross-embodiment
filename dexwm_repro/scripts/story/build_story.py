"""Build the 3D scroll presentation (run build_story_data.py and build_story3d_data.py first).

    python scripts/story/build_story.py [--artifact PATH]

Writes outputs/dexwm_story.html (open it in a browser with an internet connection: three.js and the
font load from public CDNs). With --artifact it also writes the body-only variant used for publishing
as a claude.ai Artifact. The prose numbers in story_template.html describe the epoch-54 checkpoint;
update them if you retrain.
"""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def loss_chart(hist: dict) -> str:
    ep, tr, va, st, best = hist["epoch"], hist["train"], hist["val"], hist["static"], hist["best_epoch"]
    W, H, l, r, t, b = 520, 236, 50, 14, 12, 34
    X = lambda e: l + (e - 1) / (ep[-1] - 1) * (W - l - r)
    Y = lambda v: t + (-3 - math.log10(v)) / 3 * (H - t - b)
    path = lambda xs, ys: "M" + "L".join(f"{X(e):.1f},{Y(v):.1f}" for e, v in zip(xs, ys))
    s = [f'<svg class="chart" id="loss-chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="loss-cap" '
         f'data-l="{X(1):.2f}" data-r="{X(ep[-1]):.2f}" data-t="{Y(1e-3):.2f}" data-b="{Y(1e-6):.2f}">']
    for k in range(-6, -2):
        y = Y(10 ** k)
        s.append(f'<line class="gl" x1="{l}" x2="{W - r}" y1="{y:.1f}" y2="{y:.1f}"/>')
        s.append(f'<text x="{l - 8}" y="{y + 4:.1f}" text-anchor="end">10{str(k).translate(SUP)}</text>')
    for e in (1, 20, 40, 60, 80):
        s.append(f'<text x="{X(e):.1f}" y="{H - b + 18}" text-anchor="middle">{e}</text>')
    s.append(f'<text x="{W - r}" y="{H - 4}" text-anchor="end">epoch</text>')
    ys = Y(st)
    s.append(f'<line class="base" x1="{l}" x2="{W - r}" y1="{ys:.1f}" y2="{ys:.1f}"/>')
    s.append(f'<text class="lbl" x="{W - r}" y="{ys - 7:.1f}" text-anchor="end">box stays still</text>')
    s.append(f'<path class="trn" d="{path(ep, tr)}"/>')
    s.append(f'<path class="val" d="{path(ep, va)}"/>')
    s.append(f'<text x="{X(70):.1f}" y="{Y(max(va[60:72])) - 9:.1f}" text-anchor="middle">held-out pushes</text>')
    s.append(f'<text x="{X(70):.1f}" y="{Y(min(tr[64:76])) + 18:.1f}" text-anchor="middle">training pushes</text>')
    s.append(f'<line class="ph-line" id="ph-line" x1="{X(1):.1f}" x2="{X(1):.1f}" y1="{t}" y2="{H - b}"/>')
    s.append(f'<circle class="ph-dot" id="ph-dot" cx="{X(1):.1f}" cy="{Y(va[0]):.1f}" r="5"/>')
    s.append("</svg>")
    ratio = st / va[best - 1]
    return (f'      <figure class="figure">{"".join(s)}\n'
            f'        <figcaption id="loss-cap">Prediction error per epoch, log scale. The best checkpoint (epoch {best}) '
            f'is {ratio:.0f} times more accurate than assuming the box stays still.</figcaption>\n      </figure>')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", help="also write the body-only variant for claude.ai Artifacts here")
    args = ap.parse_args()
    data = json.loads((REPO / "outputs/story3d_data.json").read_text())
    tpl = (HERE / "story_template.html").read_text()
    page = (tpl.replace("<!--LOSS_CHART-->", loss_chart(data["numbers"]["history"]))
            .replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    head, body = page.split("<!--BODY-->")

    local = body.replace("<!--VIEWER_LINK-->", '<a class="alt" href="model_demo_3d.html">Open the full 3D viewer</a>')
    out = REPO / "outputs/dexwm_story.html"
    out.write_text('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                   '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                   f"{head}</head>\n<body>{local}</body>\n</html>\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    if args.artifact:
        art = Path(args.artifact)
        art.write_text(head + body.replace("<!--VIEWER_LINK-->", ""))
        print(f"wrote {art} ({art.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
