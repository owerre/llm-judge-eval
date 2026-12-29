"""Command-line interface for running evaluations, baseline comparisons, and CI quality gates."""

from __future__ import annotations

from pathlib import Path

import typer
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.table import Table

from llm_judge_eval.ci import QualityGate
from llm_judge_eval.config import EvalConfig, load_config
from llm_judge_eval.logging_utils import configure_logging
from llm_judge_eval.pipeline import run_evaluation
from llm_judge_eval.progress import UnfinishedRunError
from llm_judge_eval.reporting import load_report, write_artifacts
from llm_judge_eval.rubrics import load_rubric
from llm_judge_eval.schemas import EvaluationReport, GateDecision

app = typer.Typer(
    name="llm-judge-eval",
    help="Check an LLM judge against human votes, and block changes that make it worse.",
    no_args_is_help=True,
)
console = Console()


def _print_summary(report: EvaluationReport, gate: GateDecision | None = None) -> None:
    m = report.metrics
    table = Table(title=f"Evaluation Summary: {report.run_name} ({report.mode})")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Samples", str(m.n_samples))
    table.add_row("Accuracy", f"{m.accuracy:.4f}")
    table.add_row("Cohen's Kappa", f"{m.cohens_kappa:.4f}")
    if m.spearman_rho is not None:
        table.add_row("Spearman Rho", f"{m.spearman_rho:.4f}")
    if report.calibration is not None:
        cal = report.calibration
        table.add_row(
            "Brier Score, before → after calibration",
            f"{cal.raw_brier:.4f} → {cal.calibrated_brier:.4f}",
        )
        table.add_row(
            "Calibration error (ECE), before → after",
            f"{cal.raw_ece:.4f} → {cal.calibrated_ece:.4f}",
        )
    else:
        if m.brier_score is not None:
            table.add_row("Brier Score", f"{m.brier_score:.4f}")
        if m.ece is not None:
            table.add_row("Calibration error (ECE)", f"{m.ece:.4f}")
    if report.reference is not None:
        longer = report.reference.longer_answer_kappa
        table.add_row("Kappa of always picking the longer answer", f"{longer:.4f}")
    if report.provider_name != "recorded":
        table.add_row("Total Tokens", f"{report.usage.total_tokens:,}")
        table.add_row("Estimated Cost (USD)", f"${report.usage.estimated_cost_usd:.4f}")
    console.print(table)

    if gate is not None:
        style = "green bold" if gate.passed else "red bold"
        console.print(f"\n[{style}]{gate.summary}[/{style}]")


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _comparison_rows(report: EvaluationReport) -> dict[str, str]:
    """The figures that tell two judges apart, ready to print."""
    m, cal, bias = report.metrics, report.calibration, report.bias
    accuracy = _percent(m.accuracy)
    if m.accuracy_ci is not None:
        accuracy += f" ({m.accuracy_ci.lower * 100:.1f} to {m.accuracy_ci.upper * 100:.1f})"
    rows = {"Accuracy (95% interval)": accuracy, "Cohen's kappa": f"{m.cohens_kappa:.3f}"}
    if report.mode == "pairwise":
        scored = [r for r in report.pairwise_results if r.scored]
        ties = sum(r.final_preference == "tie" for r in scored)
        lean = bias.verbosity_error_spearman
        rows["Verdict flips on answer swap"] = _percent(bias.position_flip_rate)
        rows["Lean toward the longer answer"] = "-" if lean is None else f"{lean:.2f}"
        rows["Calls a tie"] = _percent(ties / len(scored) if scored else None)
    elif cal is not None:
        rows["ECE, raw → calibrated"] = f"{cal.raw_ece:.3f} → {cal.calibrated_ece:.3f}"
        rows["Brier, raw → calibrated"] = f"{cal.raw_brier:.3f} → {cal.calibrated_brier:.3f}"
    return rows


def _run(cfg: EvalConfig, output_dir: Path, resume: bool) -> EvaluationReport:
    """Run the evaluation. Live judges cost money, so only their progress is saved."""
    live = cfg.provider.type == "openai_compat"
    progress = output_dir / "progress.jsonl" if live else None
    try:
        return run_evaluation(cfg, progress_path=progress, resume=resume)
    except UnfinishedRunError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc


@app.command()
def evaluate(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML evaluation config."),
    output_dir: Path = typer.Option(
        Path("artifacts/eval"), "--output-dir", "-o", help="Directory for JSON/Markdown reports."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Continue an interrupted run without judging samples twice."
    ),
    json_logs: bool = typer.Option(False, "--json-logs", help="Emit structured JSON logs."),
) -> None:
    """Run an LLM-as-a-Judge evaluation, calibration, and bias audit."""
    load_dotenv(find_dotenv(usecwd=True))
    cfg = load_config(config)
    configure_logging(level=cfg.log_level, json_format=json_logs or cfg.log_json)
    report = _run(cfg, output_dir, resume)
    paths = write_artifacts(output_dir, report)
    _print_summary(report)
    console.print(f"Artifacts written: {paths['report_json']} | {paths['report_md']}")


@app.command("ci-gate")
def ci_gate(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML CI gate config."),
    baseline: Path | None = typer.Option(
        None, "--baseline", "-b", help="Optional baseline report.json for regression detection."
    ),
    output_dir: Path = typer.Option(
        Path("artifacts/ci"), "--output-dir", "-o", help="Directory for CI artifacts."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Continue an interrupted run without judging samples twice."
    ),
    json_logs: bool = typer.Option(False, "--json-logs", help="Emit structured JSON logs."),
) -> None:
    """Run evaluation and enforce quality & regression gates (exits non-zero on failure)."""
    load_dotenv(find_dotenv(usecwd=True))
    cfg = load_config(config)
    configure_logging(level=cfg.log_level, json_format=json_logs or cfg.log_json)
    candidate = _run(cfg, output_dir, resume)
    baseline_report = load_report(baseline) if baseline is not None else None
    decision = QualityGate(cfg.gates).evaluate(candidate, baseline_report)
    paths = write_artifacts(output_dir, candidate, gate=decision)
    _print_summary(candidate, gate=decision)
    console.print(f"CI artifacts written: {paths['report_md']} | {paths['gate_json']}")
    if not decision.passed:
        raise typer.Exit(code=1)


@app.command()
def compare(
    baseline: Path = typer.Option(..., "--baseline", "-b", help="Baseline report.json path."),
    candidate: Path = typer.Option(..., "--candidate", "-n", help="Candidate report.json path."),
    config: Path = typer.Option(..., "--config", "-c", help="Config holding gate thresholds."),
    output_dir: Path = typer.Option(
        Path("artifacts/compare"), "--output-dir", "-o", help="Output directory for comparison."
    ),
) -> None:
    """Compare two saved EvaluationReport JSON files with statistical significance testing."""
    cfg = load_config(config)
    base_report = load_report(baseline)
    cand_report = load_report(candidate)
    decision = QualityGate(cfg.gates).evaluate(cand_report, base_report)
    paths = write_artifacts(output_dir, cand_report, gate=decision)
    _print_summary(cand_report, gate=decision)
    console.print(f"Comparison written: {paths['report_md']} | {paths['gate_json']}")
    if not decision.passed:
        raise typer.Exit(code=1)


@app.command("compare-judges")
def compare_judges(
    configs: list[Path] = typer.Option(
        ..., "--config", "-c", help="Config of one judge. Repeat it for every judge."
    ),
    output_dir: Path = typer.Option(
        Path("artifacts/judges"), "--output-dir", "-o", help="Directory for each judge's report."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Continue an interrupted run without judging samples twice."
    ),
) -> None:
    """Evaluate several judges on the same data and print them side by side."""
    load_dotenv(find_dotenv(usecwd=True))
    loaded = [load_config(path) for path in configs]
    if len(loaded) < 2:
        raise typer.BadParameter("Give --config at least twice.")
    if len({cfg.run_name for cfg in loaded}) < len(loaded):
        raise typer.BadParameter("Every config needs its own RUN_NAME.")
    if len({(cfg.mode, cfg.dataset_path) for cfg in loaded}) > 1:
        raise typer.BadParameter("The judges must use the same MODE and DATASET_PATH.")
    configure_logging(level="WARNING")

    reports = []
    for cfg in loaded:
        report = _run(cfg, output_dir / cfg.run_name, resume)
        write_artifacts(output_dir / cfg.run_name, report)
        reports.append(report)
    if len({(r.dataset_fingerprint, r.metrics.n_samples) for r in reports}) > 1:
        console.print("[yellow]The judges were not scored on the same samples.[/yellow]")

    unit = "pairs of answers" if reports[0].mode == "pairwise" else "single answers"
    table = Table(title=f"Judges against people: {reports[0].metrics.n_samples:,} {unit}")
    table.add_column("Metric", style="bold")
    for report in reports:
        table.add_column(report.model_name, justify="right")
    rows = [_comparison_rows(report) for report in reports]
    for name in rows[0]:
        table.add_row(name, *(row.get(name, "-") for row in rows))
    console.print(table)
    console.print(f"Full reports: {output_dir}/*/report.md")


@app.command("inspect-rubric")
def inspect_rubric(
    rubric: Path = typer.Argument(..., help="Path to a YAML rubric file."),
) -> None:
    """Validate and display a version-controlled rubric."""
    loaded = load_rubric(rubric)
    console.print(
        f"[bold]{loaded.title}[/bold] (`{loaded.id}` v{loaded.version}, mode={loaded.mode}, "
        f"scale={loaded.scale_min}-{loaded.scale_max})"
    )
    for crit in loaded.criteria:
        console.print(f"  - [cyan]{crit.name}[/cyan] (weight={crit.weight}): {crit.description}")
