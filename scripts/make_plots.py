"""Draw the README plots from the committed baselines.

Usage: make plots

Each plot is written twice, for GitHub's light and dark themes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from llm_judge_eval.datasets import load_pairwise_dataset
from llm_judge_eval.reporting import load_report
from llm_judge_eval.schemas import EvaluationReport, PairwiseSample
from llm_judge_eval.stats import bootstrap_ci
from llm_judge_eval.stats.metrics import safe_kappa

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "plots"
LABELS = ("A", "B", "tie")


@dataclass(frozen=True)
class Theme:
    """Colors for one GitHub theme."""

    name: str
    ink: str
    muted: str
    grid: str
    surface: str
    judge: str
    other: str
    ramp: tuple[str, str]


LIGHT = Theme(
    "light",
    "#191919",
    "#666666",
    "#e7e7e7",
    "#ffffff",
    "#257de0",
    "#f47230",
    ("#eef5fd", "#1757ac"),
)
DARK = Theme(
    "dark", "#efefef", "#9c9c9c", "#303030", "#0d1117", "#338ced", "#e76624", ("#14253a", "#338ced")
)


def _panel(theme: Theme, size: tuple[float, float], title: str, note: str) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=size, layout="constrained", facecolor=theme.surface)
    ax.set_facecolor(theme.surface)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=theme.muted, labelsize=10)
    ax.set_axisbelow(True)
    ax.set_title(f"{title}\n", loc="left", color=theme.ink, fontsize=13, fontweight="bold")
    ax.text(0, 1.02, note, transform=ax.transAxes, color=theme.muted, fontsize=10, va="bottom")
    return fig, ax


def _save(fig: Figure, name: str, theme: Theme) -> None:
    path = OUT / f"{name}-{theme.name}.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    # Matplotlib ends some lines with spaces, which the pre-commit checks reject.
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def _by_score(scores: np.ndarray, passed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share people preferred at each score. Raw scores only take the values 0%, 10%, ... 100%."""
    levels = np.round(scores, 1)
    values = np.unique(levels)
    return values, np.array([passed[levels == v].mean() for v in values])


def _by_group(
    scores: np.ndarray, passed: np.ndarray, n_groups: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Mean score and share people preferred in groups of equal size, from low to high score."""
    groups = np.array_split(np.argsort(scores, kind="stable"), n_groups)
    return (
        np.array([scores[g].mean() for g in groups]),
        np.array([passed[g].mean() for g in groups]),
    )


def plot_calibration(report: EvaluationReport, theme: Theme) -> None:
    rows = report.pointwise_results
    passed = np.array([float(bool(r.human_pass)) for r in rows])
    raw = np.array([r.normalized_prob for r in rows])
    fixed = np.array([r.calibrated_prob for r in rows], dtype=float)
    fig, ax = _panel(
        theme,
        (6.4, 5.4),
        "Calibration makes GPT-4's confidence honest",
        "The closer to the dashed line, the more honest the confidence",
    )
    ax.plot([0, 1], [0, 1], color=theme.muted, linewidth=1.2, linestyle=(0, (4, 4)), zorder=1)
    for (x, y), color, marker, label in (
        (_by_score(raw, passed), theme.other, "s", "Raw GPT-4"),
        (_by_group(fixed, passed), theme.judge, "o", "After calibration"),
    ):
        ax.plot(
            x,
            y,
            color=color,
            marker=marker,
            markersize=8,
            linewidth=2,
            markeredgecolor=theme.surface,
            markeredgewidth=1.5,
            label=label,
            zorder=3,
        )
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.grid(color=theme.grid, linewidth=0.8)
    ax.set_xlabel("How sure the judge is", color=theme.muted)
    ax.set_ylabel("How often people preferred the answer", color=theme.muted)
    ax.legend(loc="upper left", frameon=False, labelcolor=theme.ink, fontsize=10)
    _save(fig, "calibration", theme)


def plot_topics(report: EvaluationReport, samples: dict[str, PairwiseSample], theme: Theme) -> None:
    code = {label: i for i, label in enumerate(LABELS)}
    topics: dict[str, list[tuple[int, int, int, str]]] = {}
    for row in report.pairwise_results:
        s = samples[row.sample_id]
        longer = "A" if len(s.response_a) >= len(s.response_b) else "B"
        topics.setdefault(s.category, []).append(
            (code[s.human_preference], code[row.final_preference], code[longer], s.cluster)
        )
    results = []
    for topic, rows in topics.items():
        truth, judge, longer_rule = (np.array([r[i] for r in rows]) for i in range(3))
        interval = bootstrap_ci(
            truth,
            judge,
            lambda a, b: safe_kappa(a.tolist(), b.tolist()),
            groups=[r[3] for r in rows],
        )
        baseline = safe_kappa(truth.tolist(), longer_rule.tolist())
        results.append((interval.estimate, interval.lower, interval.upper, baseline, topic))
    results.sort()
    y = np.arange(len(results))
    kappa, low, high, rule = (np.array([r[i] for r in results]) for i in range(4))

    fig, ax = _panel(
        theme,
        (7.4, 4.6),
        "GPT-4 is weakest on code and writing",
        "Agreement with people beyond chance (Cohen's kappa), with 95% intervals",
    )
    ax.hlines(y, low, high, color=theme.judge, linewidth=2, alpha=0.55, zorder=2)
    ax.scatter(kappa, y, s=80, color=theme.judge, edgecolor=theme.surface, label="GPT-4", zorder=3)
    ax.scatter(
        rule,
        y,
        s=64,
        marker="s",
        color=theme.other,
        edgecolor=theme.surface,
        label="Rule: the longer answer wins",
        zorder=3,
    )
    for i, value in enumerate(kappa):
        ax.annotate(
            f"{value:.2f}",
            (value, i),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=theme.ink,
            fontsize=9,
        )
    ax.set_yticks(y, [r[4].capitalize() if r[4] != "stem" else "STEM" for r in results])
    ax.tick_params(axis="y", labelcolor=theme.ink)
    ax.set(xlim=(min(-0.02, rule.min() - 0.03), 0.8), ylim=(-0.6, len(results) - 0.3))
    ax.grid(axis="x", color=theme.grid, linewidth=0.8)
    ax.set_xlabel("0 = no better than chance, 1 = perfect", color=theme.muted)
    fig.legend(
        loc="outside lower center", ncols=2, frameon=False, labelcolor=theme.ink, fontsize=10
    )
    _save(fig, "topics", theme)


def plot_confusion(
    report: EvaluationReport, samples: dict[str, PairwiseSample], theme: Theme
) -> None:
    counts = np.zeros((3, 3))
    for row in report.pairwise_results:
        truth = samples[row.sample_id].human_preference
        counts[LABELS.index(truth), LABELS.index(row.final_preference)] += 1
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = _panel(
        theme,
        (6.0, 4.6),
        "When GPT-4 is wrong, a tie is usually involved",
        "Each row adds up to 100% of the pairs with that human result",
    )
    ramp = LinearSegmentedColormap.from_list("judge", theme.ramp)
    ax.pcolormesh(share, cmap=ramp, vmin=0, vmax=1, edgecolors=theme.surface, linewidth=3)
    for i in range(3):
        for j in range(3):
            dark_cell = theme is DARK or share[i, j] > 0.6
            ink = "#ffffff" if dark_cell else theme.ink
            ax.text(j + 0.5, i + 0.45, f"{share[i, j]:.0%}", ha="center", color=ink, fontsize=15)
            ax.text(
                j + 0.5,
                i + 0.7,
                f"{int(counts[i, j])} pairs",
                ha="center",
                color=ink,
                fontsize=9,
            )
    ax.invert_yaxis()
    ticks = [0.5, 1.5, 2.5]
    ax.set_xticks(ticks, ["A", "B", "Tie"])
    ax.set_yticks(ticks, ["A", "B", "Tie"])
    ax.tick_params(labelcolor=theme.ink)
    ax.set_xlabel("GPT-4 chose", color=theme.muted)
    ax.set_ylabel("People chose", color=theme.muted)
    _save(fig, "confusion", theme)


def main() -> None:
    matplotlib.use("svg")
    matplotlib.rcParams["svg.hashsalt"] = "llm-judge-eval"
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    OUT.mkdir(parents=True, exist_ok=True)
    pairwise = load_report(ROOT / "baselines/pairwise_gpt4.json")
    pointwise = load_report(ROOT / "baselines/pointwise_gpt4.json")
    dataset = load_pairwise_dataset(ROOT / "datasets/mt_bench/pairwise.jsonl")
    samples = {s.sample_id: s for s in dataset}
    for theme in (LIGHT, DARK):
        plot_calibration(pointwise, theme)
        plot_topics(pairwise, samples, theme)
        plot_confusion(pairwise, samples, theme)


if __name__ == "__main__":
    main()
