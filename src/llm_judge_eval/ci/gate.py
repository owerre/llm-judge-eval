"""Automated CI quality gate comparing candidate evaluations against thresholds & baselines."""

from __future__ import annotations

from llm_judge_eval.config import GateThresholds
from llm_judge_eval.schemas import (
    EvaluationReport,
    GateDecision,
    MetricCheck,
    SignificanceTestResult,
)
from llm_judge_eval.stats.significance import mcnemar_test, paired_permutation_test


def _pointwise_prob(item_cal: float | None, item_raw: float) -> float:
    return item_cal if item_cal is not None else item_raw


def _paired_significance(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    alpha: float,
) -> list[SignificanceTestResult]:
    tests: list[SignificanceTestResult] = []
    if baseline.mode == "pointwise" and candidate.mode == "pointwise":
        base_by_id = {r.sample_id: r for r in baseline.pointwise_results}
        cand_by_id = {r.sample_id: r for r in candidate.pointwise_results}
        common = sorted(set(base_by_id) & set(cand_by_id))
        if len(common) >= 5:
            base_probs = [
                _pointwise_prob(base_by_id[i].calibrated_prob, base_by_id[i].normalized_prob)
                for i in common
            ]
            cand_probs = [
                _pointwise_prob(cand_by_id[i].calibrated_prob, cand_by_id[i].normalized_prob)
                for i in common
            ]
            tests.append(paired_permutation_test(base_probs, cand_probs, alpha=alpha))
            base_pass = [1 if base_by_id[i].predicted_pass else 0 for i in common]
            cand_pass = [1 if cand_by_id[i].predicted_pass else 0 for i in common]
            tests.append(mcnemar_test(base_pass, cand_pass, alpha=alpha))
    elif baseline.mode == "pairwise" and candidate.mode == "pairwise":
        pw_base = {r.sample_id: r for r in baseline.pairwise_results}
        pw_cand = {r.sample_id: r for r in candidate.pairwise_results}
        common = sorted(set(pw_base) & set(pw_cand))
        if len(common) >= 5:
            base_confs = [pw_base[i].confidence for i in common]
            cand_confs = [pw_cand[i].confidence for i in common]
            tests.append(paired_permutation_test(base_confs, cand_confs, alpha=alpha))
    return tests


def evaluate_quality_gate(
    candidate: EvaluationReport,
    thresholds: GateThresholds,
    *,
    baseline: EvaluationReport | None = None,
) -> GateDecision:
    """Evaluate absolute quality gates and baseline regression checks for CI/CD pipelines."""
    checks: list[MetricCheck] = []
    m = candidate.metrics

    # 1. Absolute quality gates
    checks.append(
        MetricCheck(
            name="min_accuracy",
            passed=m.accuracy >= thresholds.min_accuracy,
            actual=m.accuracy,
            threshold=thresholds.min_accuracy,
            message=f"Accuracy {m.accuracy:.4f} >= {thresholds.min_accuracy:.4f}",
        )
    )
    checks.append(
        MetricCheck(
            name="min_cohens_kappa",
            passed=m.cohens_kappa >= thresholds.min_cohens_kappa,
            actual=m.cohens_kappa,
            threshold=thresholds.min_cohens_kappa,
            message=f"Cohen's kappa {m.cohens_kappa:.4f} >= {thresholds.min_cohens_kappa:.4f}",
        )
    )
    if m.ece is not None:
        checks.append(
            MetricCheck(
                name="max_ece",
                passed=m.ece <= thresholds.max_ece,
                actual=m.ece,
                threshold=thresholds.max_ece,
                message=f"ECE {m.ece:.4f} <= {thresholds.max_ece:.4f}",
            )
        )
    if m.brier_score is not None:
        checks.append(
            MetricCheck(
                name="max_brier_score",
                passed=m.brier_score <= thresholds.max_brier_score,
                actual=m.brier_score,
                threshold=thresholds.max_brier_score,
                message=f"Brier score {m.brier_score:.4f} <= {thresholds.max_brier_score:.4f}",
            )
        )
    if candidate.bias.position_flip_rate is not None:
        checks.append(
            MetricCheck(
                name="max_position_flip_rate",
                passed=candidate.bias.position_flip_rate <= thresholds.max_position_flip_rate,
                actual=candidate.bias.position_flip_rate,
                threshold=thresholds.max_position_flip_rate,
                message=(
                    f"Position flip rate {candidate.bias.position_flip_rate:.4f} "
                    f"<= {thresholds.max_position_flip_rate:.4f}"
                ),
            )
        )
    checks.append(
        MetricCheck(
            name="max_cost_usd",
            passed=candidate.usage.estimated_cost_usd <= thresholds.max_cost_usd,
            actual=candidate.usage.estimated_cost_usd,
            threshold=thresholds.max_cost_usd,
            message=(
                f"Estimated cost ${candidate.usage.estimated_cost_usd:.4f} "
                f"<= ${thresholds.max_cost_usd:.4f}"
            ),
        )
    )

    # 2. Baseline regression checks & statistical significance
    significance: list[SignificanceTestResult] = []
    if baseline is not None:
        significance = _paired_significance(baseline, candidate, thresholds.significance_alpha)
        any_sig = any(t.statistically_significant for t in significance)

        acc_delta = round(m.accuracy - baseline.metrics.accuracy, 4)
        acc_regressed = (-acc_delta) > thresholds.max_accuracy_regression
        acc_failed = acc_regressed and (not thresholds.require_significant_regression or any_sig)
        checks.append(
            MetricCheck(
                name="accuracy_regression",
                passed=not acc_failed,
                actual=m.accuracy,
                baseline=baseline.metrics.accuracy,
                delta=acc_delta,
                threshold=-thresholds.max_accuracy_regression,
                message=(
                    f"Accuracy delta {acc_delta:+.4f} vs baseline {baseline.metrics.accuracy:.4f} "
                    f"(max allowed drop: {thresholds.max_accuracy_regression:.4f})"
                ),
            )
        )

        kappa_delta = round(m.cohens_kappa - baseline.metrics.cohens_kappa, 4)
        kappa_regressed = (-kappa_delta) > thresholds.max_kappa_regression
        kappa_failed = kappa_regressed and (
            not thresholds.require_significant_regression or any_sig
        )
        checks.append(
            MetricCheck(
                name="kappa_regression",
                passed=not kappa_failed,
                actual=m.cohens_kappa,
                baseline=baseline.metrics.cohens_kappa,
                delta=kappa_delta,
                threshold=-thresholds.max_kappa_regression,
                message=(
                    f"Kappa delta {kappa_delta:+.4f} vs baseline "
                    f"{baseline.metrics.cohens_kappa:.4f} "
                    f"(max allowed drop: {thresholds.max_kappa_regression:.4f})"
                ),
            )
        )

        if m.ece is not None and baseline.metrics.ece is not None:
            ece_delta = round(m.ece - baseline.metrics.ece, 4)
            ece_failed = ece_delta > thresholds.max_ece_regression
            checks.append(
                MetricCheck(
                    name="ece_regression",
                    passed=not ece_failed,
                    actual=m.ece,
                    baseline=baseline.metrics.ece,
                    delta=ece_delta,
                    threshold=thresholds.max_ece_regression,
                    message=(
                        f"ECE delta {ece_delta:+.4f} vs baseline {baseline.metrics.ece:.4f} "
                        f"(max allowed increase: {thresholds.max_ece_regression:.4f})"
                    ),
                )
            )

    passed = all(c.passed for c in checks)
    failed_names = [c.name for c in checks if not c.passed]
    summary = (
        f"PASS: All {len(checks)} quality and regression gates passed."
        if passed
        else f"FAIL: {len(failed_names)}/{len(checks)} gate(s) failed ({', '.join(failed_names)})."
    )

    return GateDecision(
        passed=passed,
        candidate_run=candidate.run_name,
        baseline_run=baseline.run_name if baseline else None,
        checks=checks,
        significance=significance,
        summary=summary,
    )
