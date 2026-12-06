"""Figures for the final report (no API calls). Reads saved results; writes PNGs to report/figures/.

  python eval/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import score_answers as sa  # noqa: E402
import score_retrieval as sr  # noqa: E402

OUT = ROOT / "report" / "figures"
CONDS = ["c0", "c1", "c2", "c3", "c4", "c5", "c6"]
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(9, 3.4)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
    steps = [("C0", "Fixed 400-token\nchunks + dense\nsearch (baseline)"), ("C1", "Section-aware\nchunks with\nbreadcrumbs"),
             ("C2", "Hybrid search:\ndense + BM25,\nRRF fusion"), ("C3", "Cross-encoder\nreranks top 30\n→ top 5"),
             ("C4", "Parent-section\nexpansion\n(≤1,500 tokens)"), ("C5", "NLI check\nremoves unsup-\nported sentences"),
             ("C6", "Logistic\nregression\ndecline classifier")]
    w, gap = 12.4, 1.9
    for i, (cid, txt) in enumerate(steps):
        x = 1 + i * (w + gap)
        col = BLUE if i < 5 else ORANGE
        ax.add_patch(FancyBboxPatch((x, 9), w, 22, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=col, lw=1.6))
        ax.text(x + w / 2, 27.5, cid, ha="center", va="center", fontsize=11, fontweight="bold", color=col)
        ax.text(x + w / 2, 17.5, txt, ha="center", va="center", fontsize=7.6, color=INK, linespacing=1.3)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.1, 20), xytext=(x + w + 0.3, 20),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ax.text(1 + 2.5 * (w + gap) + w / 2, 3.5, "Retrieval and context (new answer generated with Claude Haiku 5.5)",
            ha="center", fontsize=8.5, color=BLUE)
    ax.text(1 + 5.5 * (w + gap) + w / 2, 3.5, "Post-processing of C4 answers\n(no new generation)",
            ha="center", fontsize=8.5, color=ORANGE, linespacing=1.2)
    ax.text(50, 37.5, "Each condition adds one component to the previous one; the prompt and generator stay the same.",
            ha="center", fontsize=8.5, color=INK2)
    fig.savefig(OUT / "fig1_pipeline.png"); plt.close(fig)


def bars_two(ax, labels, a, b, la, lb, ylim=(0, 1)):
    x = range(len(labels)); wd = 0.36
    ax.bar([i - wd / 2 - 0.01 for i in x], a, wd, color=BLUE, label=la)
    ax.bar([i + wd / 2 + 0.01 for i in x], b, wd, color=ORANGE, label=lb)
    for i, (u, v) in enumerate(zip(a, b)):
        ax.text(i - wd / 2 - 0.01, u + 0.015, f"{u:.2f}", ha="center", fontsize=7.5, color=INK)
        ax.text(i + wd / 2 + 0.01, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_ylim(*ylim)


def fig_retrieval(R):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, name in ((axes[0], "recall", "Recall@5"), (axes[1], "rr", "MRR")):
        bars_two(ax, [c.upper() for c in R["dev"]], [R["dev"][c][key] for c in R["dev"]],
                 [R["test"][c][key] for c in R["test"]], "Development (29 answerable)", "Test (56 answerable)")
        ax.set_title(name, loc="left", fontsize=10.5, color=INK)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig2_retrieval.png"); plt.close(fig)


def fig_correctness(S):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = list(range(len(CONDS)))
    for split, col, lab in (("dev", BLUE, "Development (29 answerable)"), ("test", ORANGE, "Test (56 answerable)")):
        y = [S[split][c]["correctness"] for c in CONDS]
        ax.plot(x, y, color=col, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=lab)
        for i, v in enumerate(y):
            ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([c.upper() for c in CONDS]); ax.set_ylim(0, 1)
    ax.set_ylabel("Mean correctness score\n(correct = 1, partial = 0.5)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig3_correctness.png"); plt.close(fig)


def fig_steps(D):
    pairs = [("c0", "c1"), ("c1", "c2"), ("c2", "c3"), ("c3", "c4"), ("c4", "c5"), ("c5", "c6"), ("c0", "c4"), ("c0", "c6")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, split, col in ((axes[0], "dev", BLUE), (axes[1], "test", ORANGE)):
        for k, (a, b) in enumerate(pairs):
            m, lo, hi = sa.compare(D[split][a], D[split][b], "score", lambda p: p["answerable"])
            y = len(pairs) - 1 - k
            sig = lo > 0 or hi < 0
            ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot([m], [y], "o", color=col if sig else "white", mec=col, mew=1.8, ms=7)
        ax.axvline(0, color=INK2, lw=0.9); ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
        ax.set_title("Development set" if split == "dev" else "Test set", loc="left", fontsize=10.5)
        ax.set_xlabel("Change in correctness score (95% CI)")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
        ax.axhline(1.5, color=GRID, lw=1, ls="--")
    axes[0].set_yticks(range(len(pairs))); axes[0].set_yticklabels([f"{a.upper()} → {b.upper()}" for a, b in reversed(pairs)])
    fig.text(0.99, 0.005, "Filled dot: interval excludes 0", ha="right", fontsize=7.5, color=INK2)
    fig.tight_layout(); fig.savefig(OUT / "fig4_step_changes.png"); plt.close(fig)


def fig_response_types(D):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    kinds = [("full_answer", "Full answer", BLUE), ("partial_decline", "Partial decline", YELLOW), ("decline", "Decline", ORANGE)]
    for ax, split in zip(axes, ("dev", "test")):
        bottom = [0.0] * len(CONDS)
        for kind, lab, col in kinds:
            vals = []
            for c in CONDS:
                ans = [j for j in D[split][c].values() if j["answerable"] == "yes"]
                vals.append(sum(j["response_type"] == kind for j in ans) / len(ans))
            ax.bar(range(len(CONDS)), vals, 0.62, bottom=bottom, color=col, label=lab, edgecolor="white", linewidth=1.5)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([c.upper() for c in CONDS]); ax.set_ylim(0, 1)
        ax.set_title(("Development" if split == "dev" else "Test") + " set: answerable questions", loc="left", fontsize=10.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(); fig.savefig(OUT / "fig5_response_types.png"); plt.close(fig)


def fig_nli(split="test"):
    sys.path.insert(0, str(ROOT / "src"))
    import verify_nli as v
    judged = sa.load("c4", split, "v3", 1)
    scores = {json.loads(l)["qid"]: json.loads(l)["units"]
              for l in open(ROOT / "results" / "c5" / f"nli_scores_{split}_v3_run1.jsonl", encoding="utf-8")}
    sup, uns = [], []
    for qid, j in judged.items():
        ent = {u["text"]: u["entail"] for u in scores.get(qid, []) if u["checked"] and v.is_claim(u["text"])}
        for c in j["claims"]:
            if c["text"] in ent:
                (uns if c["label"] == "unsupported" else sup).append(ent[c["text"]])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bins = [i / 20 for i in range(21)]
    ax.hist([uns, sup], bins=bins, stacked=True, color=[ORANGE, BLUE], edgecolor="white", linewidth=1.2,
            label=[f"Judge: unsupported (n = {len(uns)})", f"Judge: supported (n = {len(sup)})"])
    ax.axvline(0.5, color=INK, lw=1, ls="--")
    ax.text(0.49, 60, "Threshold 0.5:\nclaims to the left\nare removed by C5", ha="right", fontsize=7.5, color=INK)
    ax.set_xlabel("NLI entailment probability for the claim"); ax.set_ylabel("Claims")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig6_nli_scores.png"); plt.close(fig)
    return len(sup), len(uns)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, S, D = {}, {}, {}
    for split in ("dev", "test"):
        D[split] = {c: sa.load(c, split, "v3", 1) for c in CONDS}
        S[split] = {c: sa.summarise(D[split][c]) for c in CONDS}
        R[split] = {}
        for c in ["c0", "c1", "c2", "c3"]:
            R[split][c] = retrieval_means(c, split)
    fig_pipeline(); fig_retrieval(R); fig_correctness(S); fig_steps(D); fig_response_types(D)
    print("NLI histogram (supported, unsupported):", fig_nli())
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


def retrieval_means(cond: str, split: str) -> dict:
    import csv
    Q = {r["qid"]: r for r in csv.DictReader(open(sr.QUESTIONS[split], encoding="utf-8"))}
    recs = [json.loads(l) for l in open(ROOT / "results" / cond / f"{split}_v3_run1.jsonl", encoding="utf-8")]
    rows = [sr.score_record(r["retrieved"], sr.split_ids(Q[r["qid"]]["gold_sections"]), 5)
            for r in recs if Q[r["qid"]]["answerable"] == "yes"]
    return {k: sum(x[k] for x in rows) / len(rows) for k in ("hit", "recall", "rr")}


if __name__ == "__main__":
    main()
