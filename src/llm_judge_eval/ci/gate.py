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
    """Run paired statistical tests on true correctness (McNemar) and Brier error (permutation)."""
    tests: list[SignificanceTestResult] = []
    if baseline.mode == "pointwise" and candidate.mode == "pointwise":
        base_by_id = {r.sample_id: r for r in baseline.pointwise_results}
        cand_by_id = {r.sample_id: r for r in candidate.pointwise_results}
        common = sorted(set(base_by_id) & set(cand_by_id))
        if len(common) >= 5:
            # 1. Exact McNemar test on paired correctness (not raw pass/fail predictions)
            if all(
                base_by_id[i].is_correct is not None and cand_by_id[i].is_correct is not None
                for i in common
            ):
                base_corr = [1 if base_by_id[i].is_correct else 0 for i in common]
                cand_corr = [1 if cand_by_id[i].is_correct else 0 for i in common]
                result = mcnemar_test(base_corr, cand_corr, alpha=alpha)
                result.candidate_worse = sum(cand_corr) < sum(base_corr)
                tests.append(result)

            # 2. Paired permutation test on per-sample Brier error (p - y)^2, where both answered
            common = [i for i in common if base_by_id[i].scored and cand_by_id[i].scored]
            if len(common) >= 5 and all(
                base_by_id[i].human_pass is not None and cand_by_id[i].human_pass is not None
                for i in common
            ):
                base_err = [
                    (
                        _pointwise_prob(
                            base_by_id[i].calibrated_prob, base_by_id[i].normalized_prob
                        )
                        - (1.0 if base_by_id[i].human_pass else 0.0)
                    )
                    ** 2
                    for i in common
                ]
                cand_err = [
                    (
                        _pointwise_prob(
                            cand_by_id[i].calibrated_prob, cand_by_id[i].normalized_prob
                        )
                        - (1.0 if cand_by_id[i].human_pass else 0.0)
                    )
                    ** 2
                    for i in common
                ]
                result = paired_permutation_test(base_err, cand_err, alpha=alpha)
                result.candidate_worse = sum(cand_err) > sum(base_err)
                tests.append(result)
    elif baseline.mode == "pairwise" and candidate.mode == "pairwise":
        pw_base = {r.sample_id: r for r in baseline.pairwise_results}
        pw_cand = {r.sample_id: r for r in candidate.pairwise_results}
        common = sorted(set(pw_base) & set(pw_cand))
        if len(common) >= 5 and all(
            pw_base[i].is_correct is not None and pw_cand[i].is_correct is not None for i in common
        ):
            base_corr = [1 if pw_base[i].is_correct else 0 for i in common]
            cand_corr = [1 if pw_cand[i].is_correct else 0 for i in common]
            result = mcnemar_test(base_corr, cand_corr, alpha=alpha)
            result.candidate_worse = sum(cand_corr) < sum(base_corr)
            tests.append(result)
    return tests


def _regression_confirmed(
    tests: list[SignificanceTestResult], test_name: str, *, required: bool
) -> bool:
    """Whether a drop beyond the tolerance should fail the gate.

    With `required`, the drop must be backed by the matching paired test, in the worse direction.
    If that test could not run there is no evidence of noise, so the drop fails the gate.
    """
    if not required:
        return True
    matching = [t for t in tests if t.test_name == test_name]
    return not matching or any(t.statistically_significant and t.candidate_worse for t in matching)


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
    n_judged = max(1, len(candidate.pointwise_results) + len(candidate.pairwise_results))
    parse_err_rate = round(candidate.parse_errors / n_judged, 4)
    checks.append(
        MetricCheck(
            name="max_parse_error_rate",
            passed=parse_err_rate <= thresholds.max_parse_error_rate,
            actual=parse_err_rate,
            threshold=thresholds.max_parse_error_rate,
            message=(
                f"Parse error rate {parse_err_rate:.4f} <= {thresholds.max_parse_error_rate:.4f}"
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

    # 2. Baseline compatibility & statistically grounded regression checks
    significance: list[SignificanceTestResult] = []
    if baseline is not None:
        same_mode = baseline.mode == candidate.mode
        same_dataset = baseline.dataset_fingerprint == candidate.dataset_fingerprint
        checks.append(
            MetricCheck(
                name="baseline_dataset_match",
                passed=same_mode and same_dataset,
                actual=1.0 if (same_mode and same_dataset) else 0.0,
                threshold=1.0,
                message=(
                    "Baseline and candidate share mode and dataset fingerprint"
                    if (same_mode and same_dataset)
                    else (
                        f"Baseline mismatch: mode ({baseline.mode} vs {candidate.mode}) or "
                        f"dataset fingerprint ({baseline.dataset_fingerprint} vs "
                        f"{candidate.dataset_fingerprint})"
                    )
                ),
            )
        )

        # The offline judge cannot read a rubric, so its score says nothing about a rubric change.
        if candidate.simulated_telemetry:
            same_rubric = baseline.rubric_fingerprint == candidate.rubric_fingerprint
            checks.append(
                MetricCheck(
                    name="rubric_unchanged_offline",
                    passed=same_rubric,
                    actual=1.0 if same_rubric else 0.0,
                    threshold=1.0,
                    message=(
                        "Rubric matches the baseline"
                        if same_rubric
                        else "The rubric changed: evaluate it with a live judge, then update "
                        "the baseline. The offline judge cannot assess rubric changes."
                    ),
                )
            )

        if same_mode and same_dataset:
            significance = _paired_significance(baseline, candidate, thresholds.significance_alpha)
            required = thresholds.require_significant_regression
            decisions_worse = _regression_confirmed(
                significance, "mcnemar_exact", required=required
            )
            probabilities_worse = _regression_confirmed(
                significance, "paired_permutation", required=required
            )

            acc_delta = round(m.accuracy - baseline.metrics.accuracy, 4)
            acc_regressed = (-acc_delta) > thresholds.max_accuracy_regression
            acc_failed = acc_regressed and decisions_worse
            checks.append(
                MetricCheck(
                    name="accuracy_regression",
                    passed=not acc_failed,
                    actual=m.accuracy,
                    baseline=baseline.metrics.accuracy,
                    delta=acc_delta,
                    threshold=-thresholds.max_accuracy_regression,
                    message=(
                        f"Accuracy delta {acc_delta:+.4f} vs baseline "
                        f"{baseline.metrics.accuracy:.4f} "
                        f"(max allowed drop: {thresholds.max_accuracy_regression:.4f})"
                    ),
                )
            )

            kappa_delta = round(m.cohens_kappa - baseline.metrics.cohens_kappa, 4)
            kappa_regressed = (-kappa_delta) > thresholds.max_kappa_regression
            kappa_failed = kappa_regressed and decisions_worse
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
                ece_failed = ece_delta > thresholds.max_ece_regression and probabilities_worse
                checks.append(
                    MetricCheck(
                        name="ece_regression",
                        passed=not ece_failed,
                        actual=m.ece,
                        baseline=baseline.metrics.ece,
                        delta=ece_delta,
                        threshold=thresholds.max_ece_regression,
                        message=(
                            f"ECE delta {ece_delta:+.4f} vs baseline "
                            f"{baseline.metrics.ece:.4f} "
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
