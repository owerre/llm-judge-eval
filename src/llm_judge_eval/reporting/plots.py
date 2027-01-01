"""Charts for the notebook and the README, in GitHub's light and dark themes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from llm_judge_eval.schemas import EvaluationReport, PairwiseSample
from llm_judge_eval.stats import bootstrap_ci
from llm_judge_eval.stats.metrics import safe_kappa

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
    cell: str


LIGHT = Theme(
    name="light",
    ink="#191919",
    muted="#666666",
    grid="#e7e7e7",
    surface="#ffffff",
    judge="#6d4fd8",
    second="#c77700",
    other="#7a7a7a",
    cell="#f4f4f4",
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
    cell="#1a1f27",
)


def _panel(theme: Theme, size: tuple[float, float], title: str, note: str) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=size, layout="constrained", facecolor=theme.surface)
    ax.set_facecolor(theme.surface)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=theme.muted, labelsize=10)
    ax.set_axisbelow(True)
    ax.set_title(f"{title}\n", loc="left", color=theme.ink, fontsize=13, fontweight="bold")
    ax.annotate(
        note,
        (0, 1),
        xycoords="axes fraction",
        xytext=(0, 6),
        textcoords="offset points",
        color=theme.muted,
        fontsize=10,
        va="bottom",
    )
    return fig, ax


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


def plot_calibration(reports: dict[str, EvaluationReport], theme: Theme = LIGHT) -> Figure:
    fig, ax = _panel(
        theme,
        (7.4, 7.0),
        "Calibration makes both judges' confidence honest",
        "The closer to the dashed line, the more honest the confidence",
    )
    ax.plot([0, 1], [0, 1], color=theme.muted, linewidth=1.2, linestyle=(0, (4, 4)), zorder=1)
    styles = ((theme.judge, "o"), (theme.second, "D"))
    for (name, report), (color, marker) in zip(reports.items(), styles, strict=True):
        rows = report.pointwise_results
        passed = np.array([float(bool(r.human_pass)) for r in rows])
        raw = np.array([r.normalized_prob for r in rows])
        fixed = np.array([r.calibrated_prob for r in rows], dtype=float)
        size = 8 if marker == "o" else 7
        ax.plot(
            *_by_score(raw, passed),
            color=color,
            marker=marker,
            markersize=size,
            linewidth=1.6,
            linestyle=(0, (1.5, 1.5)),
            markerfacecolor=theme.surface,
            markeredgewidth=1.6,
            label=f"{name}, raw",
            zorder=3,
        )
        ax.plot(
            *_by_group(fixed, passed),
            color=color,
            marker=marker,
            markersize=size,
            linewidth=2.2,
            markeredgecolor=theme.surface,
            markeredgewidth=1.2,
            label=f"{name}, calibrated",
            zorder=4,
        )
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.grid(color=theme.grid, linewidth=0.8)
    ax.set_xlabel("How sure the judge is", color=theme.muted)
    ax.set_ylabel("How often people preferred the answer", color=theme.muted)
    ax.legend(loc="upper left", frameon=False, labelcolor=theme.ink, fontsize=10)
    return fig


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
    theme: Theme = LIGHT,
) -> Figure:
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
    return fig


def plot_confusion(
    reports: dict[str, EvaluationReport], samples: dict[str, PairwiseSample], theme: Theme = LIGHT
) -> Figure:
    """One matrix with a bar per judge in each cell. One flat color per judge; height is size."""
    fig, ax = _panel(
        theme,
        (7.4, 6.0),
        "When a judge is wrong, a tie is usually involved",
        "For each judge, a row adds up to 100% of the pairs with that human result",
    )
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((j + 0.03, i + 0.04), 0.94, 0.92, color=theme.cell, linewidth=0))
    for side, ((name, report), color) in enumerate(
        zip(reports.items(), (theme.judge, theme.second), strict=True)
    ):
        counts = np.zeros((3, 3))
        for row in report.pairwise_results:
            truth = samples[row.sample_id].human_preference
            counts[LABELS.index(truth), LABELS.index(row.final_preference)] += 1
        share = counts / counts.sum(axis=1, keepdims=True)
        for i in range(3):
            for j in range(3):
                height = 0.66 * share[i, j]
                left, bottom = j + 0.13 + side * 0.39, i + 0.96
                ax.add_patch(
                    Rectangle((left, bottom - height), 0.35, height, color=color, linewidth=0)
                )
                ax.annotate(
                    f"{share[i, j]:.0%}",
                    (left + 0.175, bottom - height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    color=theme.ink,
                    fontsize=13,
                )
        ax.scatter([], [], s=80, marker="s", color=color, label=name)
    ax.set(xlim=(0, 3), ylim=(3, 0))
    ticks = [0.5, 1.5, 2.5]
    ax.set_xticks(ticks, ["A", "B", "Tie"])
    ax.set_yticks(ticks, ["A", "B", "Tie"])
    ax.tick_params(labelcolor=theme.ink)
    ax.set_xlabel("The judge chose", color=theme.muted)
    ax.set_ylabel("People chose", color=theme.muted)
    fig.legend(
        loc="outside lower center", ncols=2, frameon=False, labelcolor=theme.ink, fontsize=10
    )
    return fig


def plot_by_voters(intervals: Mapping[str, pd.DataFrame], theme: Theme = LIGHT) -> Figure:
    """Each judge's accuracy by how united the voters were. Frames hold estimate, lower, upper."""
    fig, ax = _panel(
        theme,
        (7.4, 4.4),
        "Judges struggle on the pairs that divide people",
        "Share of verdicts that match the most common vote, with 95% intervals",
    )
    for side, ((name, rows), color) in enumerate(
        zip(intervals.items(), (theme.judge, theme.second), strict=True)
    ):
        x = np.arange(len(rows)) + (side - 0.5) * 0.36
        ax.bar(x, rows["estimate"], width=0.32, color=color, label=name)
        ax.vlines(x, rows["lower"], rows["upper"], color=theme.ink, linewidth=1.2)
        for xi, value, top in zip(x, rows["estimate"], rows["upper"], strict=True):
            ax.annotate(
                f"{value:.0%}",
                (xi, top),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                color=theme.ink,
                fontsize=10.5,
            )
    labels = list(next(iter(intervals.values())).index)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.tick_params(axis="x", labelcolor=theme.ink)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=theme.grid, linewidth=0.8)
    fig.legend(
        loc="outside lower center", ncols=2, frameon=False, labelcolor=theme.ink, fontsize=10
    )
    return fig


def plot_length(rates: pd.DataFrame, theme: Theme = LIGHT) -> Figure:
    """How often people and each judge pick the longer answer, by how much longer it is."""
    fig, ax = _panel(
        theme,
        (7.4, 4.4),
        "GPT-4 favors long answers more than people do",
        "Share of winners that were the longer answer. 50% means length does not matter",
    )
    x = np.arange(len(rates))
    styles = ((theme.ink, "s"), (theme.judge, "o"), (theme.second, "D"))
    for name, (color, marker) in zip(rates.columns, styles, strict=True):
        ax.plot(
            x,
            rates[name],
            color=color,
            marker=marker,
            markersize=7.5,
            linewidth=2.2,
            markeredgecolor=theme.surface,
            label=name,
        )
    ax.axhline(0.5, color=theme.muted, linewidth=1.2, linestyle=(0, (4, 4)))
    ax.set_xticks(x, list(rates.index))
    ax.set_xlabel("How much longer the longer answer is", color=theme.muted)
    ax.set_ylim(0.45, 0.9)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=theme.grid, linewidth=0.8)
    ax.legend(loc="upper left", frameon=False, labelcolor=theme.ink, fontsize=10)
    return fig


def plot_policies(policies: pd.DataFrame, chosen: str, theme: Theme = LIGHT) -> Figure:
    """Share of verdicts accepted without a person against how often those match people."""
    fig, ax = _panel(
        theme,
        (7.4, 4.4),
        "A second judge is a better filter than a second order",
        "Each dot is a rule for accepting Haiku's verdict without asking a person",
    )
    for name, row in policies.iterrows():
        x, y = row["accepted"], row["agrees with people"]
        picked = name == chosen
        ax.scatter(
            x,
            y,
            s=110 if picked else 70,
            color=theme.judge if picked else theme.other,
            edgecolor=theme.surface,
            zorder=3,
        )
        above = name != "Same verdict, and a clear winner"
        beside = name == "Both judges agree"
        ax.annotate(
            str(name),
            (x, y),
            xytext=(11, 0) if beside else (0, 11 if above else -12),
            textcoords="offset points",
            ha="left" if beside else "center",
            va="center" if beside else "bottom" if above else "top",
            color=theme.ink,
            fontsize=9.5,
            fontweight="bold" if picked else "normal",
        )
    ax.set(xlim=(0.55, 1.1), ylim=(0.62, 0.79))
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(color=theme.grid, linewidth=0.8)
    ax.set_xlabel("Pairs decided without a person", color=theme.muted)
    ax.set_ylabel("Accepted verdicts that match people", color=theme.muted)
    return fig


def plot_smallest_drop(
    drops: pd.Series, marks: Mapping[int, str], limit: float, theme: Theme = LIGHT
) -> Figure:
    """The smallest accuracy drop a paired test can find, by number of questions."""
    fig, ax = _panel(
        theme,
        (7.4, 4.4),
        "80 questions will miss most 2-point drops",
        "Smallest accuracy drop found 4 times out of 5, by number of questions",
    )
    ax.plot(drops.index, drops, color=theme.judge, linewidth=2.4)
    ax.axhline(limit, color=theme.second, linewidth=1.6, linestyle=(0, (4, 4)))
    ax.annotate(
        f"The gate's limit: {limit:.0%}",
        (drops.index[-1], limit),
        xytext=(0, -6),
        textcoords="offset points",
        ha="right",
        va="top",
        color=theme.ink,
        fontsize=10,
    )
    for questions, label in marks.items():
        value = drops[questions]
        ax.scatter(questions, value, s=70, color=theme.judge, edgecolor=theme.surface, zorder=3)
        ax.annotate(
            f"{label}: {value * 100:.1f} points",
            (questions, value),
            xytext=(9, 5),
            textcoords="offset points",
            color=theme.ink,
            fontsize=10,
        )
    ax.set(xlim=(0, drops.index[-1] + 5), ylim=(0, 0.13))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(color=theme.grid, linewidth=0.8)
    ax.set_xlabel("Questions in the test set", color=theme.muted)
    ax.set_ylabel("Smallest drop found", color=theme.muted)
    return fig


def save_readme_plots(charts: Mapping[str, Callable[[Theme], Figure]], folder: Path) -> None:
    """Write each README chart twice, for GitHub's light and dark themes."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in charts.items():
        for theme in (LIGHT, DARK):
            path = folder / f"{name}-{theme.name}.svg"
            fig = draw(theme)
            with plt.rc_context({"svg.hashsalt": "llm-judge-eval"}):
                fig.savefig(path, metadata={"Date": None})
            plt.close(fig)
            # Matplotlib ends some lines with spaces, which the pre-commit checks reject.
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
