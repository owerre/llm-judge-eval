"""CI quality gate: absolute limits, and regression checks against a baseline report."""

from __future__ import annotations

from llm_judge_eval.ci.regression import PairedComparison
from llm_judge_eval.config import GateThresholds
from llm_judge_eval.schemas import (
    EvaluationReport,
    GateDecision,
    MetricCheck,
    SignificanceTestResult,
)


class QualityGate:
    """Decides whether a candidate report may merge."""

    def __init__(self, thresholds: GateThresholds) -> None:
        self._limits = thresholds

    def evaluate(
        self, candidate: EvaluationReport, baseline: EvaluationReport | None = None
    ) -> GateDecision:
        """Run every check that applies to the candidate and return the decision."""
        checks = self._absolute_checks(candidate)
        significance: list[SignificanceTestResult] = []
        if baseline is not None:
            comparable = self._comparability_check(candidate, baseline)
            checks.append(comparable)
            # The offline judge cannot read a rubric, so it says nothing about a rubric change.
            if candidate.simulated_telemetry:
                checks.append(self._offline_rubric_check(candidate, baseline))
            if comparable.passed:
                comparison = PairedComparison(
                    baseline, candidate, alpha=self._limits.significance_alpha
                )
                significance = comparison.tests
                checks.extend(self._regression_checks(candidate, baseline, comparison))

        failed = [c.name for c in checks if not c.passed]
        return GateDecision(
            passed=not failed,
            candidate_run=candidate.run_name,
            baseline_run=baseline.run_name if baseline else None,
            checks=checks,
            significance=significance,
            summary=(
                f"FAIL: {len(failed)}/{len(checks)} gate(s) failed ({', '.join(failed)})."
                if failed
                else f"PASS: All {len(checks)} quality and regression gates passed."
            ),
        )

    def _absolute_checks(self, report: EvaluationReport) -> list[MetricCheck]:
        limits, metrics = self._limits, report.metrics
        checks = [
            self._at_least("min_accuracy", "Accuracy", metrics.accuracy, limits.min_accuracy),
            self._at_least(
                "min_cohens_kappa", "Cohen's kappa", metrics.cohens_kappa, limits.min_cohens_kappa
            ),
        ]
        # These depend on the evaluation mode, and are skipped when the report has no value.
        for name, label, value, limit in (
            ("max_ece", "ECE", metrics.ece, limits.max_ece),
            ("max_brier_score", "Brier score", metrics.brier_score, limits.max_brier_score),
            (
                "max_position_flip_rate",
                "Position flip rate",
                report.bias.position_flip_rate,
                limits.max_position_flip_rate,
            ),
        ):
            if value is not None:
                checks.append(self._at_most(name, label, value, limit))

        n_judged = max(1, len(report.pointwise_results) + len(report.pairwise_results))
        checks.append(
            self._at_most(
                "max_parse_error_rate",
                "Parse error rate",
                round(report.parse_errors / n_judged, 4),
                limits.max_parse_error_rate,
            )
        )
        checks.append(
            self._at_most(
                "max_cost_usd",
                "Estimated cost",
                report.usage.estimated_cost_usd,
                limits.max_cost_usd,
                unit="$",
            )
        )
        return checks

    def _regression_checks(
        self,
        candidate: EvaluationReport,
        baseline: EvaluationReport,
        comparison: PairedComparison,
    ) -> list[MetricCheck]:
        """Fail a drop beyond its limit, if the matching paired test confirms it when required."""
        limits, new, old = self._limits, candidate.metrics, baseline.metrics
        required = limits.require_significant_regression
        verdicts_worse = not required or comparison.confirms_regression("mcnemar_exact")
        probabilities_worse = not required or comparison.confirms_regression("paired_permutation")

        checks = [
            self._drop_check(
                "accuracy_regression",
                "Accuracy",
                new.accuracy,
                old.accuracy,
                limits.max_accuracy_regression,
                confirmed=verdicts_worse,
            ),
            self._drop_check(
                "kappa_regression",
                "Kappa",
                new.cohens_kappa,
                old.cohens_kappa,
                limits.max_kappa_regression,
                confirmed=verdicts_worse,
            ),
        ]
        if new.ece is not None and old.ece is not None:
            delta = round(new.ece - old.ece, 4)
            limit = limits.max_ece_regression
            checks.append(
                MetricCheck(
                    name="ece_regression",
                    passed=not (delta > limit and probabilities_worse),
                    actual=new.ece,
                    baseline=old.ece,
                    delta=delta,
                    threshold=limit,
                    message=(
                        f"ECE delta {delta:+.4f} vs baseline {old.ece:.4f} "
                        f"(max allowed increase: {limit:.4f})"
                    ),
                )
            )
        return checks

    @staticmethod
    def _comparability_check(
        candidate: EvaluationReport, baseline: EvaluationReport
    ) -> MetricCheck:
        matches = (
            baseline.mode == candidate.mode
            and baseline.dataset_fingerprint == candidate.dataset_fingerprint
        )
        return MetricCheck(
            name="baseline_dataset_match",
            passed=matches,
            actual=float(matches),
            threshold=1.0,
            message=(
                "Baseline and candidate share mode and dataset fingerprint"
                if matches
                else f"Baseline mismatch: mode ({baseline.mode} vs {candidate.mode}) or dataset "
                f"fingerprint ({baseline.dataset_fingerprint} vs {candidate.dataset_fingerprint})"
            ),
        )

    @staticmethod
    def _offline_rubric_check(
        candidate: EvaluationReport, baseline: EvaluationReport
    ) -> MetricCheck:
        same = baseline.rubric_fingerprint == candidate.rubric_fingerprint
        return MetricCheck(
            name="rubric_unchanged_offline",
            passed=same,
            actual=float(same),
            threshold=1.0,
            message=(
                "Rubric matches the baseline"
                if same
                else "The rubric changed: evaluate it with a live judge, then update "
                "the baseline. The offline judge cannot assess rubric changes."
            ),
        )

    @staticmethod
    def _drop_check(
        name: str, label: str, new: float, old: float, limit: float, *, confirmed: bool
    ) -> MetricCheck:
        delta = round(new - old, 4)
        return MetricCheck(
            name=name,
            passed=not (-delta > limit and confirmed),
            actual=new,
            baseline=old,
            delta=delta,
            threshold=-limit,
            message=(
                f"{label} delta {delta:+.4f} vs baseline {old:.4f} (max allowed drop: {limit:.4f})"
            ),
        )

    @staticmethod
    def _at_least(name: str, label: str, value: float, limit: float) -> MetricCheck:
        return MetricCheck(
            name=name,
            passed=value >= limit,
            actual=value,
            threshold=limit,
            message=f"{label} {value:.4f} >= {limit:.4f}",
        )

    @staticmethod
    def _at_most(
        name: str, label: str, value: float, limit: float, *, unit: str = ""
    ) -> MetricCheck:
        return MetricCheck(
            name=name,
            passed=value <= limit,
            actual=value,
            threshold=limit,
            message=f"{label} {unit}{value:.4f} <= {unit}{limit:.4f}",
        )
