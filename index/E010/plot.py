"""Render seed-paired E010 figures using only the checked-in diagnostics."""

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from index.E010.compare import HERE, MODELS, PRIMARY, SEEDS, STEPS, load


INK = "#233441"
BLUE, GREEN, ORANGE = "#0067A0", "#00765F", "#B74900"
READOUTS = (("A   Single 3", BLUE, "o"), ("B   3/3 at L1", GREEN, "s"), ("C   3/3 at L2", ORANGE, "^"))
PROBES = (("linear_mse", "Linear"), ("knn_mse", "kNN"))
PAIRS = ((1, 0, "B − A", GREEN), (2, 1, "C − B", ORANGE), (2, 0, "C − A", BLUE))
STYLE = {
    "font.size": 8, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
    "axes.edgecolor": "#96A4AB", "axes.linewidth": .6, "axes.titleweight": "bold",
    "axes.titlesize": 9, "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2,
    "ytick.major.size": 0, "xtick.labelsize": 7.5, "legend.frameon": False,
}


def paired_marks(ax, y, initial, final, color):
    ax.plot([initial, final], [y, y], color=color, lw=1.1)
    ax.plot(initial, y, "o", mfc="white", mec=color, mew=1, ms=4.8)
    ax.plot(final, y, "D", color=color, ms=3.1)


def pair_key(fig, *, constant=False):
    keys = [Line2D([], [], ls="none", marker="o", color=INK, mfc="white", ms=5,
                   label="Untrained baseline"),
            Line2D([], [], ls="none", marker="D", color=INK, ms=3.5, label="Update 2,188")]
    if constant:
        keys.append(Line2D([], [], ls=":", color=INK, lw=1.2, label="Training mean predictor"))
    fig.legend(handles=keys, loc="upper center", ncol=len(keys))


def decomposition(scores):
    fig = Figure(figsize=(7.1, 5.4))
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.16, right=.98, bottom=.115, top=.834, wspace=.11, hspace=.29)
    fig.text(.5, .918, "A   Single 3 at L1          B   3/3 at L1          C   3/3 at L2", ha="center")
    positions = [4 * group + i for group in range(3) for i in range(3)]
    for row, (probe, name) in enumerate(PROBES):
        for ax, (suffix, target) in zip(axes[row], (("", "Both targets"), ("_alpha", "α"), ("_zeta", "ζ"))):
            key = probe + suffix
            ax.set_title(f"{name}  ·  {target}")
            ax.set(xlim=(-.67, .58), xticks=(-.6, -.3, 0, .3), ylim=(10.7, -.7))
            ax.set_yticks(positions, list(SEEDS) * 3)
            ax.axvline(0, lw=.9, color="#727F86")
            for group, (left, right, label, color) in enumerate(PAIRS):
                if ax == axes[row, 0]:
                    ax.text(-.17, 4 * group + 1, label, ha="right", va="center", color=color,
                            weight="bold", transform=ax.get_yaxis_transform())
                for i, seed in enumerate(SEEDS):
                    y = group * 4 + i
                    ax.axhline(y, color="#E4E9EC", lw=.6, zorder=0)
                    gaps = [scores[seed, *PRIMARY[left], t][key] - scores[seed, *PRIMARY[right], t][key]
                            for t in (0, STEPS[-1])]
                    paired_marks(ax, y, *gaps, color)
        axes[row, 0].text(-.035, 1.04, "Seed", ha="right", size=7.5, transform=axes[row, 0].transAxes)
    pair_key(fig)
    fig.supxlabel("Paired difference in validation MSE   (negative favors the first readout)", size=8, y=.02)
    return fig


def history(scores):
    fig = Figure(figsize=(7.1, 4.7))
    axes = fig.subplots(2, 3, sharex=True, sharey="row")
    fig.subplots_adjust(left=.093, right=.975, top=.79, bottom=.14, hspace=.17, wspace=.115)
    for col, seed in enumerate(SEEDS):
        axes[0, col].set_title(f"Seed {seed}", pad=8)
        for row, (key, name) in enumerate(PROBES):
            ax = axes[row, col]
            ax.set_xticks(STEPS, ("0", "547", "1,094", "1,641", "2,188"))
            ax.tick_params(axis="x", labelsize=7)
            ax.set(xlim=(-102, 2310), ylim=(.35, .98) if row == 0 else (.75, 1.72))
            ax.set_yticks((.4, .6, .8) if row == 0 else (.8, 1., 1.2, 1.4, 1.6))
            if not col:
                ax.set_ylabel(f"{name} MSE")
            ax.grid(axis="y", lw=.5, color="#E1E7EA")
            ax.axhline(scores[seed, "3", 1, 0]["constant_mse"], ls=":", lw=1.15, color=INK)
            for (model, level), (_, color, marker) in zip(PRIMARY, READOUTS, strict=True):
                values = [scores[seed, model, level, t][key] for t in STEPS]
                # The two L1 initializations coincide, so draw their reference once.
                if (model, level) != PRIMARY[1]:
                    ax.axhline(values[0], color=color, ls="--", lw=.9)
                ax.plot(STEPS, values, color=color, lw=1.25, marker=marker, ms=4, mec="white", mew=.45)
    handles = [Line2D([], [], marker=marker, color=color, label=label, lw=1.3, ms=4)
               for label, color, marker in READOUTS]
    fig.legend(handles=handles, loc="upper center", ncol=3)
    baseline = [Line2D([], [], color=INK, ls=style, lw=1.1, label=label) for style, label in
                (("--", "Untrained baseline"), (":", "Training mean predictor"))]
    fig.legend(handles=baseline, loc="upper center", bbox_to_anchor=(.5, .94), ncol=2)
    fig.supxlabel("Optimizer updates", size=8, y=.02)
    return fig


def contexts(scores):
    fig = Figure(figsize=(7.1, 5.3))
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.16, right=.98, top=.87, bottom=.12, wspace=.1)
    for ax, (key, name) in zip(axes, (*PROBES, ("mean_mse", "Mean of both probes")), strict=True):
        ax.set_title(name, pad=8)
        ax.set(xlim=(.3, 1.69), xticks=(.4, .8, 1.2, 1.6), ylim=(19.7, -.78))
        ax.axvline(scores[3, "3", 1, 0]["constant_mse"], ls=":", lw=1.2, color=INK)
        for group, seed in enumerate(SEEDS):
            if ax == axes[0]:
                ax.text(-.04, group * 7 - .8, f"Seed {seed}", ha="right", weight="bold",
                        transform=ax.get_yaxis_transform())
            for i, model in enumerate(MODELS):
                level = 2 if "/" in model else 1
                y = group * 7 + i
                ax.axhline(y, color="#E4E9EC", lw=.6, zorder=0)
                values = [scores[seed, model, level, t][key] for t in (0, STEPS[-1])]
                paired_marks(ax, y, *values, BLUE if level == 1 else ORANGE)
    axes[0].set_yticks([group * 7 + i for group in range(3) for i in range(6)],
                       [m if "/" in m else f"Single {m}" for m in MODELS] * 3)
    pair_key(fig, constant=True)
    fig.supxlabel("Top-level validation MSE   (lower is better)", size=8, y=.024)
    return fig


if __name__ == "__main__":
    scores = load()
    with mpl.rc_context(STYLE):
        for render in (decomposition, history, contexts):
            fig = render(scores)
            fig.savefig(HERE / f"{render.__name__}.pdf", metadata={"CreationDate": None})
            fig.savefig(HERE / f"{render.__name__}.png", dpi=600)
