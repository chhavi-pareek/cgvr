"""Palace egress: people still inside vs time, full-detail crowd against MassLOD and PARITY.

Input: bench/logs/doorflow/palace_curve.csv (ParityDoorFlow -doorCurve; the demo's own crowd,
world seed 1, spawn 12345, 8000 agents), columns seed, policy, heading, seconds, inside.
Output: figures/out/egress_palace.{pdf,png}. Conventions: figures/SPEC.md.
"""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "bench/logs/doorflow/palace_curve.csv"
OUT = ROOT / "figures/out"
COL = {"reference": "#000000", "masslod": "#D55E00", "parity": "#0072B2"}
NEED = {"seed", "policy", "heading", "seconds", "inside"}


def load():
    with open(SRC) as f:
        rows = list(csv.DictReader(f))
    missing = NEED - set(rows[0]) if rows else NEED
    if missing:
        sys.exit(f"egress: {SRC} lacks columns {sorted(missing)}")
    curves = {}
    for r in rows:
        curves.setdefault((r["policy"], r["heading"]), []).append((int(r["seconds"]) / 60.0, int(r["inside"])))
    for need in [("reference", "any"), ("masslod", "watch"), ("masslod", "away"), ("parity", "watch")]:
        if need not in curves:
            sys.exit(f"egress: no {need} curve in {SRC}")
    return {k: sorted(v) for k, v in curves.items()}


def at(curve, minutes):
    return next(v for t, v in curve if abs(t - minutes) < 1e-6)


def main():
    c = load()
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    xs = lambda k: [t for t, _ in c[k]]  # noqa: E731
    ys = lambda k: [v / 1000 for _, v in c[k]]  # noqa: E731
    ax.plot(xs(("reference", "any")), ys(("reference", "any")), color=COL["reference"], lw=1.6, label="Reference (full fidelity)")
    ax.plot(xs(("masslod", "watch")), ys(("masslod", "watch")), color=COL["masslod"], lw=1.2, label="MassLOD baseline, watching")
    ax.plot(xs(("masslod", "away")), ys(("masslod", "away")), color=COL["masslod"], lw=0.7, ls=(0, (3, 2)), label="MassLOD baseline, turned away")
    ax.plot(xs(("parity", "watch")), ys(("parity", "watch")), color=COL["parity"], lw=1.2, label="PARITY (either view)")
    for m in (5, 10):
        ax.axvline(m, color="#999999", lw=0.5, zorder=0)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.3)
    ax.set_xlabel("time since the start (min; seats released at 8 s)")
    ax.set_ylabel("people still inside (thousands)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=7)
    end = c[("reference", "any")][-1][0]
    for k, txt, dy in [(("reference", "any"), "full detail", 5), (("masslod", "watch"), "MassLOD", 0), (("parity", "watch"), "PARITY", -5)]:
        y = c[k][-1][1] / 1000
        ax.annotate(txt, (end, y), xytext=(4, dy), textcoords="offset points", va="center", fontsize=7, color=COL[k[0]],
                    annotation_clip=False)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"egress_palace.{ext}", dpi=300)
    for m in (5, 10, c[("reference", "any")][-1][0]):
        r = at(c[("reference", "any")], m)
        line = [f"{m:5.2f} min: reference {r:5d} inside"]
        for k in [("masslod", "watch"), ("masslod", "away"), ("parity", "watch"), ("parity", "away")]:
            if k in c:
                v = at(c[k], m)
                line.append(f"{k[0]} {k[1]} {v:5d} ({100 * (v - r) / r:+.0f}%)")
        print("   ".join(line))
    print(f"wrote {OUT / 'egress_palace.png'}")


if __name__ == "__main__":
    main()
