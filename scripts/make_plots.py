"""Draw the README plots from the committed baselines and saved verdicts.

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

from llm_judge_eval.config import load_config
from llm_judge_eval.datasets import load_pairwise_dataset
from llm_judge_eval.pipeline import run_evaluation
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
    second: str
    other: str
    ramp: tuple[str, str]
    second_ramp: tuple[str, str]


LIGHT = Theme(
    name="light",
    ink="#191919",
    muted="#666666",
    grid="#e7e7e7",
    surface="#ffffff",
    judge="#6d4fd8",
    second="#c77700",
    other="#7a7a7a",
    ramp=("#f2effc", "#5b3cc4"),
    second_ramp=("#fcf3e4", "#a86200"),
)
DARK = Theme(
    name="dark",
    ink="#efefef",
    muted="#9c9c9c",
    grid="#303030",
    surface="#0d1117",
    judge="#8f78f0",
    second="#d08a1c",
    other="#9a9a9a",
    ramp=("#1e1a35", "#7458dc"),
    second_ramp=("#2b2010", "#a96c10"),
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


def plot_calibration(reports: dict[str, EvaluationReport], theme: Theme) -> None:
    fig, axes = plt.subplots(
        1, len(reports), figsize=(9.6, 5.6), layout="constrained", facecolor=theme.surface
    )
    fig.suptitle(
        "Calibration makes both judges' confidence honest",
        x=0.01,
        ha="left",
        color=theme.ink,
        fontsize=13,
        fontweight="bold",
    )
    ticks = np.linspace(0, 1, 6)
    colors = (theme.judge, theme.second)
    for ax, (name, report), color in zip(axes, reports.items(), colors, strict=True):
        rows = report.pointwise_results
        passed = np.array([float(bool(r.human_pass)) for r in rows])
        raw = np.array([r.normalized_prob for r in rows])
        fixed = np.array([r.calibrated_prob for r in rows], dtype=float)
        ax.set_facecolor(theme.surface)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=theme.muted, labelsize=10)
        ax.set_axisbelow(True)
        ax.plot([0, 1], [0, 1], color=theme.muted, linewidth=1.2, linestyle=(0, (4, 4)), zorder=1)
        for (x, y), line_color, marker, label in (
            (_by_score(raw, passed), theme.other, "s", f"Raw {name}"),
            (_by_group(fixed, passed), color, "o", "After calibration"),
        ):
            ax.plot(
                x,
                y,
                color=line_color,
                marker=marker,
                markersize=8,
                linewidth=2,
                markeredgecolor=theme.surface,
                markeredgewidth=1.5,
                label=label,
                zorder=3,
            )
        ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
        ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
        ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
        ax.grid(color=theme.grid, linewidth=0.8)
        ax.set_xlabel(f"How sure {name} is", color=theme.ink, fontsize=11)
        ax.legend(loc="upper left", frameon=False, labelcolor=theme.ink, fontsize=10)
    axes[0].set_ylabel("How often people preferred the answer", color=theme.ink, fontsize=11)
    fig.supxlabel(
        "The closer to the dashed line, the more honest the confidence",
        color=theme.muted,
        fontsize=10,
    )
    _save(fig, "calibration", theme)


def _topic_kappas(
    report: EvaluationReport, samples: dict[str, PairwiseSample]
) -> dict[str, tuple[float, float, float]]:
    """Kappa per topic, with an interval that resamples whole questions."""
    code = {label: i for i, label in enumerate(LABELS)}
    topics: dict[str, list[tuple[int, int, str]]] = {}
    for row in report.pairwise_results:
        s = samples[row.sample_id]
        topics.setdefault(s.category, []).append(
            (code[s.human_preference], code[row.final_preference], s.cluster)
        )
    result = {}
    for topic, rows in topics.items():
        interval = bootstrap_ci(
            np.array([r[0] for r in rows]),
            np.array([r[1] for r in rows]),
            lambda a, b: safe_kappa(a.tolist(), b.tolist()),
            groups=[r[2] for r in rows],
        )
        result[topic] = (interval.estimate, interval.lower, interval.upper)
    return result


def _longer_rule_kappas(samples: dict[str, PairwiseSample]) -> dict[str, float]:
    topics: dict[str, tuple[list[str], list[str]]] = {}
    for s in samples.values():
        truth, longer = topics.setdefault(s.category, ([], []))
        truth.append(s.human_preference)
        longer.append("A" if len(s.response_a) >= len(s.response_b) else "B")
    return {topic: safe_kappa(truth, longer) for topic, (truth, longer) in topics.items()}


def plot_topics(
    gpt4: EvaluationReport,
    haiku: EvaluationReport,
    samples: dict[str, PairwiseSample],
    theme: Theme,
) -> None:
    first, second = _topic_kappas(gpt4, samples), _topic_kappas(haiku, samples)
    rule = _longer_rule_kappas(samples)
    topics = sorted(first, key=lambda topic: first[topic][0])
    y = np.arange(len(topics))

    fig, ax = _panel(
        theme,
        (7.4, 6.2),
        "Both judges are weakest on code and writing",
        "Agreement with people beyond chance (Cohen's kappa), with 95% intervals",
    )
    for kappas, shift, color, marker, label in (
        (first, 0.17, theme.judge, "o", "GPT-4"),
        (second, -0.17, theme.second, "D", "Haiku 5.5"),
    ):
        value, low, high = (np.array([kappas[t][i] for t in topics]) for i in range(3))
        ax.hlines(y + shift, low, high, color=color, linewidth=2, alpha=0.55, zorder=2)
        ax.scatter(
            value,
            y + shift,
            s=72 if marker == "o" else 52,
            marker=marker,
            color=color,
            edgecolor=theme.surface,
            label=label,
            zorder=3,
        )
        for i, topic in enumerate(topics):
            ax.annotate(
                f"{kappas[topic][0]:.2f}",
                (high[i], i + shift),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=theme.ink,
                fontsize=9,
            )
    ax.scatter(
        [rule[t] for t in topics],
        y,
        s=56,
        marker="s",
        color=theme.other,
        edgecolor=theme.surface,
        label="Rule: the longer answer wins",
        zorder=3,
    )
    ax.set_yticks(y, [t.capitalize() if t != "stem" else "STEM" for t in topics])
    ax.tick_params(axis="y", labelcolor=theme.ink)
    ax.set(xlim=(min(-0.02, min(rule.values()) - 0.03), 0.8), ylim=(-0.6, len(topics) - 0.4))
    ax.grid(axis="x", color=theme.grid, linewidth=0.8)
    ax.set_xlabel("0 = no better than chance, 1 = perfect", color=theme.muted)
    fig.legend(
        loc="outside lower center", ncols=3, frameon=False, labelcolor=theme.ink, fontsize=10
    )
    _save(fig, "topics", theme)


def plot_confusion(
    reports: dict[str, EvaluationReport], samples: dict[str, PairwiseSample], theme: Theme
) -> None:
    fig, axes = plt.subplots(
        1, len(reports), figsize=(9.6, 4.8), layout="constrained", facecolor=theme.surface
    )
    fig.suptitle(
        "When a judge is wrong, a tie is usually involved",
        x=0.01,
        ha="left",
        color=theme.ink,
        fontsize=13,
        fontweight="bold",
    )
    ticks = [0.5, 1.5, 2.5]
    ramps = (theme.ramp, theme.second_ramp)
    for ax, (name, report), colors in zip(axes, reports.items(), ramps, strict=True):
        ramp = LinearSegmentedColormap.from_list(name, colors)
        counts = np.zeros((3, 3))
        for row in report.pairwise_results:
            truth = samples[row.sample_id].human_preference
            counts[LABELS.index(truth), LABELS.index(row.final_preference)] += 1
        share = counts / counts.sum(axis=1, keepdims=True)
        ax.set_facecolor(theme.surface)
        ax.spines[:].set_visible(False)
        ax.pcolormesh(share, cmap=ramp, vmin=0, vmax=1, edgecolors=theme.surface, linewidth=3)
        for i in range(3):
            for j in range(3):
                dark_cell = theme is DARK or share[i, j] > 0.6
                ink = "#ffffff" if dark_cell else theme.ink
                ax.text(j + 0.5, i + 0.5, f"{share[i, j]:.0%}", ha="center", color=ink, fontsize=15)
                pairs = f"{int(counts[i, j])} pairs"
                ax.text(j + 0.5, i + 0.74, pairs, ha="center", color=ink, fontsize=9)
        ax.invert_yaxis()
        ax.set_xticks(ticks, ["A", "B", "Tie"])
        ax.set_yticks(ticks, ["A", "B", "Tie"])
        ax.tick_params(length=0, labelcolor=theme.ink)
        ax.set_xlabel(f"{name} chose", color=theme.ink, fontsize=11)
    axes[0].set_ylabel("People chose", color=theme.ink, fontsize=11)
    fig.supxlabel(
        "Each row adds up to 100% of the pairs with that human result",
        color=theme.muted,
        fontsize=10,
    )
    _save(fig, "confusion", theme)


def main() -> None:
    matplotlib.use("svg")
    matplotlib.rcParams["svg.hashsalt"] = "llm-judge-eval"
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    OUT.mkdir(parents=True, exist_ok=True)
    pairwise = load_report(ROOT / "baselines/pairwise_gpt4.json")
    pointwise = load_report(ROOT / "baselines/pointwise_gpt4.json")
    haiku = run_evaluation(
        load_config(ROOT / "configs/pairwise_haiku_recorded.yaml"), base_dir=ROOT
    )
    haiku_ratings = run_evaluation(
        load_config(ROOT / "configs/pointwise_haiku_recorded.yaml"), base_dir=ROOT
    )
    dataset = load_pairwise_dataset(ROOT / "datasets/mt_bench/pairwise.jsonl")
    samples = {s.sample_id: s for s in dataset}
    for theme in (LIGHT, DARK):
        plot_calibration({"GPT-4": pointwise, "Haiku 5.5": haiku_ratings}, theme)
        plot_topics(pairwise, haiku, samples, theme)
        plot_confusion({"GPT-4": pairwise, "Haiku 5.5": haiku}, samples, theme)


if __name__ == "__main__":
    main()
