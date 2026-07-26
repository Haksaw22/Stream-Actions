"""Figures for the VLM status article. All numbers come from committed artifacts in
research/logs/ (see REVALIDATION.md for the artifact-by-artifact sourcing).

Palette/chrome follow a simple dataviz discipline: a validated categorical order,
one hue reserved for magnitude, muted chrome, direct labels, no rainbow, no dual axes.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))

# -- palette (light mode) ------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"      # series 1
ORANGE = "#eb6834"    # series 2
FONT = {"family": "sans-serif",
        "sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"]}

plt.rcParams.update({
    "font.family": FONT["family"], "font.sans-serif": FONT["sans-serif"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": False, "font.size": 10,
})


def _despine(ax, keep=("bottom",)):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


# -- 1. concept diagram --------------------------------------------------------
def f_bet():
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, tc=INK, fs=9.5, style="round,pad=0.12"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style,
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color=tc, fontsize=fs)

    def arrow(x0, y0, x1, y1, color=INK2, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.4,
                                     color=color, linestyle=ls))

    # world -> projector -> LM -> thin actions -> world (loop)
    box(0.15, 1.4, 1.9, 1.2, "world\n(partially\nobserved)", SURFACE, BASELINE)
    box(2.75, 1.4, 1.7, 1.2, "projector\n(learned)", "#e8f0fb", BLUE)
    box(5.1, 1.15, 2.2, 1.7, "pretrained LM\nsequence machinery\n(the substrate)",
        "#e8f0fb", BLUE)
    box(8.0, 1.4, 1.85, 1.2, "thin primitives\nuse · forward · attack",
        SURFACE, BASELINE)
    arrow(2.05, 2.0, 2.75, 2.0)
    arrow(4.45, 2.0, 5.1, 2.0)
    arrow(7.3, 2.0, 8.0, 2.0)
    # loop back
    ax.add_patch(FancyArrowPatch((8.9, 1.4), (1.1, 1.4),
                                 connectionstyle="arc3,rad=0.28",
                                 arrowstyle="-|>", mutation_scale=13,
                                 lw=1.2, color=MUTED, linestyle=(0, (4, 3))))
    ax.text(5.0, 0.28, "actions feed back as context — behaviour is streamed, not planned",
            ha="center", color=MUTED, fontsize=8.7)

    # scaffold above
    box(3.3, 3.15, 2.3, 0.72, "language scaffold\n(grounds early, then fades)",
        "#fdeee7", ORANGE, fs=8.7)
    arrow(4.9, 3.15, 5.7, 2.85, color=ORANGE)
    # anchored tokens note
    box(7.0, 3.15, 2.75, 0.72, "action tokens start AT their\nword embeddings",
        "#fdeee7", ORANGE, fs=8.7)
    arrow(8.0, 3.15, 7.0, 2.85, color=ORANGE)

    ax.set_title("The bet: an LLM as an action substrate, meaning left to context",
                 fontsize=11.5, color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "f_bet.png"), dpi=180)
    plt.close(fig)


# -- 2. anchoring: structured prior, not semantics ----------------------------
def f_anchor():
    # committed sources: research/logs/discriminate.log, anchor_matched.log
    conds = [
        ("random init", 0.700),
        ("random, norm-matched", 0.722),
        ("GPT-2, up-scaled norm", 0.755),
        ("GloVe, correct words", 0.822),
        ("GloVe, shuffled", 0.844),
        ("GPT-2, shuffled words", 0.878),
        ("GPT-2, correct words", 0.956),
    ]
    labels = [c[0] for c in conds]
    vals = [c[1] for c in conds]
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    y = range(len(conds))
    ax.barh(y, vals, height=0.62, color=BLUE, zorder=3)
    ax.axvline(0.333, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(0.345, -0.42, "chance 0.33", color=MUTED, fontsize=8.5,
            va="center", ha="left")
    for yi, v in zip(y, vals):
        ax.text(v + 0.012, yi, f"{v:.2f}", va="center", color=INK2, fontsize=9)
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("held-out analogy accuracy (3 seeds, mean)")
    _despine(ax)
    ax.set_title("Word-anchoring helps — but shuffled words work almost as well,\n"
                 "and the benefit needs small norm: a structured prior, not semantics",
                 fontsize=10.5, loc="left", color=INK)
    ax.annotate("", xy=(0.878, 5.5), xytext=(0.956, 5.5),
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.text(0.87, 5.5, "gap within seed noise  ", ha="right", va="center",
            color=INK2, fontsize=8.2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "f_anchor.png"), dpi=180)
    plt.close(fig)


# -- 3. belief-state inference (item 6) ---------------------------------------
def f_belief():
    # committed source: research/logs/item6_repro.log (+ live re-run in revalidation/)
    cats = ["before\nevidence", "after\nevidence", "retained\n(mode absent\nfrom input)",
            "obs-only\ncontrol"]
    full = [0.235, 0.998, 0.998, 0.228]
    ctrl = [0.216, 0.235, 0.232, 0.228]
    x = range(len(cats))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar([i - w / 2 for i in x], full, width=w - 0.03, color=BLUE,
           label="full model", zorder=3)
    ax.bar([i + w / 2 for i in x], ctrl, width=w - 0.03, color=ORANGE,
           label="no-outcome control", zorder=3)
    ax.axhline(0.25, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(len(cats) - 0.52, 0.265, "chance 0.25", color=MUTED, fontsize=8.5)
    for i, v in zip(x, full):
        ax.text(i - w / 2, v + 0.025, f"{v:.3f}".rstrip("0").rstrip("."),
                ha="center", color=INK2, fontsize=8.6)
    ax.set_xticks(list(x), cats, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("hidden-mode decode accuracy")
    _despine(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("A thin primitive's meaning is inferred from interaction history\n"
                 "(held-out episodes, 3 seeds; pooled permutation p < 0.0022)",
                 fontsize=10.5, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "f_belief.png"), dpi=180)
    plt.close(fig)


# -- 4. the composition ladder -------------------------------------------------
def f_ladder():
    # committed sources: research/logs/disent_results/*.json (independent repro set),
    # research/logs/disent_ext.log. Means over 3 seeds.
    rows = [  # (label, value, has_conjunction)
        ("competition routing (RIMs-style)", 0.018, False),
        ("factored readout, monolithic memory", 0.074, False),
        ("separate slots, joint readout", 0.082, False),
        ("split output head only", 0.062, False),
        ("monolithic GRU", 0.116, False),
        ("monolithic GRU, 2× capacity", 0.319, False),
        ("slots + factored readout, no router", 0.471, True),
        ("slots + factored readout (discovered)", 0.522, True),
        ("slots + factored readout (imposed)", 0.845, True),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    y = range(len(rows))
    colors = [BLUE if r[2] else BASELINE for r in rows]
    ax.barh(y, [r[1] for r in rows], height=0.62, color=colors, zorder=3)
    ax.axvline(0.111, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(0.111, -0.62, "chance 0.11", color=MUTED, fontsize=8.5, ha="center")
    ax.axvline(0.94, color=MUTED, lw=1, ls=(0, (1, 2)), zorder=2)
    ax.text(0.94, -0.62, "seen ≈0.94", color=MUTED, fontsize=8.5, ha="center")
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.012, yi, f"{r[1]:.2f}", va="center", color=INK2, fontsize=9)
    ax.set_yticks(list(y), [r[0] for r in rows], fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("held-out (novel factor combination) behavioural accuracy")
    _despine(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
               plt.Rectangle((0, 0), 1, 1, color=BASELINE)]
    ax.legend(handles, ["separate slots × per-factor readout (the conjunction)",
                        "missing one or both"],
              frameon=False, loc="lower right", fontsize=8.8)
    ax.set_title("Composition does not emerge — it appears only when factored\n"
                 "structure is imposed on memory AND readout (both are necessary)",
                 fontsize=10.5, loc="left", color=INK)
    note = ("‘imposed’ 0.84 is partly by-construction (held-out combos reduce to two\n"
            "in-distribution single-factor reads); the honest novelty number is ‘discovered’ 0.52")
    ax.text(0.995, 0.42, note, transform=ax.transAxes, ha="right", va="bottom",
            color=MUTED, fontsize=7.8, style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "f_ladder.png"), dpi=180)
    plt.close(fig)


# -- 5. the retracted headline -------------------------------------------------
def f_retraction():
    # committed source: research/logs/latent_merge_stream_results/*.json
    rows = [
        ("random policy", 20, BASELINE, ""),
        ("scratch LM, any mode", 20, BASELINE, ""),
        ("frozen GPT-2, learned soft merge", 20, BLUE, "the on-thesis route"),
        ("frozen GPT-2, caption text", 30, BLUE, "the ‘celebrated’ cell"),
        ("scripted forager (demonstrator)", 65, BASELINE, "79.5% censored at the cap"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    y = range(len(rows))
    ax.barh(y, [r[1] for r in rows], height=0.6, color=[r[2] for r in rows], zorder=3)
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.8, yi, f"{r[1]}", va="center", color=INK2, fontsize=9.5)
        if r[3]:
            ax.text(1.2, yi, r[3], va="center", color=SURFACE if r[2] == BLUE else INK2,
                    fontsize=8.2, style="italic")
    ax.axvline(20, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(21.2, -0.40, "hunger floor: 20 = never ate", color=MUTED,
            fontsize=8.5, va="center", ha="left")
    ax.set_yticks(list(y), [r[0] for r in rows], fontsize=9)
    ax.set_xlim(0, 72)
    ax.set_xlabel("survival, median steps (horizon 65)")
    _despine(ax)
    ax.text(44, 2.62, "median 30 ≈ one apple eaten; single seed;\nno learned component "
            "(metrics bit-identical\nacross disposition-inverted projectors)",
            color=MUTED, fontsize=8.2, style="italic", va="center")
    ax.set_title("The retracted headline: ‘emergent foraging’ was a\n"
                 "zero-training caption-prompting baseline",
                 fontsize=10.5, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "f_retraction.png"), dpi=180)
    plt.close(fig)


# -- 6. induction copy-loop GIF ------------------------------------------------
def f_copyloop_gif():
    # committed source: REVIEW-2026-06-10.md §6h mechanism probe:
    # P("forward") with 0 prior occurrences 0.000; after one occurrence 0.918;
    # pins 0.92–0.99 for the rest of the rollout.
    frames = [
        (0.000, 'zero occurrences of “i should forward” in context',
         "P(forward) = 0.000"),
        (0.918, "after exactly ONE occurrence", "P(forward) = 0.918"),
        (0.96, "…and it never lets go (pins 0.92–0.99)",
         "the stream becomes an echo"),
    ]
    paths = []
    for i, (p, cap, lab) in enumerate(frames):
        fig, ax = plt.subplots(figsize=(5.4, 3.0))
        ax.bar([0], [p], width=0.45, color=ORANGE if p > 0.5 else BLUE, zorder=3)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.8, 0.8)
        ax.set_xticks([0], ["next action = previous action"])
        ax.set_ylabel("probability")
        ax.text(0, p + 0.04, lab, ha="center", color=INK2, fontsize=10)
        ax.set_title(f"The induction copy-loop\n{cap}", fontsize=11, color=INK)
        _despine(ax)
        path = os.path.join(HERE, f"_copyloop_{i}.png")
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)

    from PIL import Image
    imgs = [Image.open(p) for p in paths]
    # normalize sizes
    w = min(im.width for im in imgs)
    h = min(im.height for im in imgs)
    imgs = [im.crop((0, 0, w, h)) for im in imgs]
    imgs[0].save(os.path.join(HERE, "f_copyloop.gif"), save_all=True,
                 append_images=imgs[1:], duration=[1400, 1700, 2600], loop=0)
    for p in paths:
        os.remove(p)


if __name__ == "__main__":
    f_bet()
    f_anchor()
    f_belief()
    f_ladder()
    f_retraction()
    f_copyloop_gif()
    print("figures written to", HERE)
