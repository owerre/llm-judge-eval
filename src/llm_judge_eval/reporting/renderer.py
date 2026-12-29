"""JSON and Markdown report serialization for local inspection and GitHub Actions summaries."""

from __future__ import annotations

import json
from pathlib import Path

from llm_judge_eval.schemas import EvaluationReport, GateDecision


def load_report(path: str | Path) -> EvaluationReport:
    """Load an EvaluationReport JSON artifact from disk."""
    report_path = Path(path)
    if not report_path.exists():
        raise FileNotFoundError(f"Evaluation report not found: {report_path}")
    return EvaluationReport.model_validate_json(report_path.read_text(encoding="utf-8"))


def _fmt_opt(value: float | None, fmt: str = ".4f") -> str:
    return "n/a" if value is None else format(value, fmt)


def render_markdown_report(
    report: EvaluationReport,
    gate: GateDecision | None = None,
) -> str:
    """Render a concise, structured Markdown report suitable for PR comments or Step Summaries."""
    m = report.metrics
    u = report.usage
    sim_tag = " *(simulated offline telemetry)*" if report.simulated_telemetry else ""
    lines: list[str] = [
        f"# LLM-as-a-Judge Evaluation Report — `{report.run_name}`",
        "",
        f"- **Mode:** `{report.mode}` | **Provider:** "
        f"`{report.provider_name}` (`{report.model_name}`)",
        f"- **Rubric:** `{report.rubric_id}` (`v{report.rubric_version}`) | "
        f"**Samples:** `{m.n_samples}` (parse errors: `{report.parse_errors}`)",
        f"- **Telemetry:** `{u.total_tokens:,}` tokens | `{u.latency_ms:.1f}` ms total | "
        f"`${u.estimated_cost_usd:.4f}` est. USD{sim_tag}",
        "",
    ]

    if gate is not None:
        badge = "PASS" if gate.passed else "FAIL"
        lines.extend(
            [
                f"## CI Quality Gate: **{badge}**",
                "",
                f"> {gate.summary}",
                "",
                "| Check | Status | Actual | Threshold | Baseline | Delta |",
                "| :--- | :---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for c in gate.checks:
            st = "PASS" if c.passed else "FAIL"
            base = _fmt_opt(c.baseline)
            delta = "n/a" if c.delta is None else f"{c.delta:+.4f}"
            lines.append(
                f"| `{c.name}` | **{st}** | {c.actual:.4f} | {c.threshold:.4f} | {base} | {delta} |"
            )
        lines.append("")
        if gate.significance:
            lines.extend(
                [
                    "### Paired Statistical Significance vs Baseline",
                    "",
                    "| Test | Statistic | p-value | Significant (alpha) |",
                    "| :--- | ---: | ---: | :---: |",
                ]
            )
            for t in gate.significance:
                sig = f"Yes (< {t.alpha})" if t.statistically_significant else f"No (>= {t.alpha})"
                lines.append(f"| `{t.test_name}` | {t.statistic:.4f} | {t.p_value:.6f} | {sig} |")
            lines.append("")

    acc_ci = f"[{m.accuracy_ci.lower:.4f}, {m.accuracy_ci.upper:.4f}]" if m.accuracy_ci else "n/a"
    kap_ci = f"[{m.kappa_ci.lower:.4f}, {m.kappa_ci.upper:.4f}]" if m.kappa_ci else "n/a"
    spearman_str = f"{_fmt_opt(m.spearman_rho)} ({_fmt_opt(m.spearman_p_value, '.4g')})"

    lines.extend(
        [
            "## Agreement & Probabilistic Metrics",
            "",
            "| Metric | Value | 95% Bootstrap CI |",
            "| :--- | ---: | :--- |",
            f"| Accuracy | {m.accuracy:.4f} | {acc_ci} |",
            f"| Precision | {m.precision:.4f} | — |",
            f"| Recall | {m.recall:.4f} | — |",
            f"| F1 Score | {m.f1:.4f} | — |",
            f"| Cohen's Kappa | {m.cohens_kappa:.4f} | {kap_ci} |",
            f"| Quadratic Weighted Kappa | {_fmt_opt(m.weighted_kappa)} | — |",
            f"| Spearman Rho (p-value) | {spearman_str} | — |",
            f"| Brier Score | {_fmt_opt(m.brier_score)} | — |",
            f"| Expected Calibration Error (ECE) | {_fmt_opt(m.ece)} | — |",
            "",
        ]
    )

    if report.calibration is not None:
        cal = report.calibration
        acc_delta = cal.calibrated_accuracy - cal.raw_accuracy
        params_str = ", ".join(f"{k}={v}" for k, v in cal.parameters.items()) or "none"
        lines.extend(
            [
                f"## Out-of-Fold Calibration (`{cal.method}`, {cal.n_folds}-fold CV)",
                "",
                f"Fitted full-data parameters: `{params_str}`",
                "",
                "| Metric | Raw Judge | Calibrated Judge | Improvement |",
                "| :--- | ---: | ---: | ---: |",
                f"| Brier Score | {cal.raw_brier:.4f} | {cal.calibrated_brier:.4f} | "
                f"{cal.brier_improvement:+.4f} |",
                f"| ECE | {cal.raw_ece:.4f} | {cal.calibrated_ece:.4f} | "
                f"{cal.ece_improvement:+.4f} |",
                f"| Accuracy | {cal.raw_accuracy:.4f} | {cal.calibrated_accuracy:.4f} | "
                f"{acc_delta:+.4f} |",
                "",
            ]
        )

    b = report.bias
    flip_val = _fmt_opt(b.position_flip_rate)
    err_rho = _fmt_opt(b.verbosity_error_spearman)
    if b.verbosity_error_p_value is not None:
        err_rho += f" (p={b.verbosity_error_p_value:.4f})"
    exact_match = _fmt_opt(b.consistency_exact_match)
    lines.extend(
        [
            "## Bias & Judge Consistency Diagnostics",
            "",
            "| Diagnostic | Value |",
            "| :--- | ---: |",
            f"| Position Swap Flip Rate (n={b.position_n_pairs}) | {flip_val} |",
            f"| First-Slot Selection Rate | {_fmt_opt(b.position_first_slot_rate)} |",
            f"| Verbosity vs Raw Score Spearman | {_fmt_opt(b.verbosity_score_spearman)} |",
            f"| Verbosity Partial Spearman (controlling for human score) | {err_rho} |",
            f"| Multi-Trial Exact Match (trials={b.consistency_n_trials}) | {exact_match} |",
            f"| Multi-Trial Mean Score Std | {_fmt_opt(b.consistency_mean_std)} |",
            "",
        ]
    )

    return "\n".join(lines)


def write_artifacts(
    output_dir: str | Path,
    report: EvaluationReport,
    gate: GateDecision | None = None,
) -> dict[str, Path]:
    """Write machine-readable JSON and human-readable Markdown artifacts to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    report_json = out / "report.json"
    report_json.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )

    report_md = out / "report.md"
    report_md.write_text(render_markdown_report(report, gate=gate), encoding="utf-8")

    written: dict[str, Path] = {"report_json": report_json, "report_md": report_md}
    if gate is not None:
        gate_json = out / "gate.json"
        gate_json.write_text(
            json.dumps(gate.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        written["gate_json"] = gate_json
    return written
