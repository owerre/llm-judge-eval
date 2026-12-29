"""Configuration models and YAML loader for evaluation runs and CI gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_judge_eval.schemas import CalibrationMethod, EvalMode


class ProviderConfig(BaseModel):
    """LLM judge provider configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["mock", "recorded", "openai_compat"] = "mock"
    model: str = "mock-judge-v1"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = Field(
        default=0.0, ge=0.0, le=2.0, description="None leaves it out; some models reject it"
    )
    response_format: Literal["json_object", "none"] = Field(
        default="json_object", description="'none' leaves it out and relies on the prompt"
    )
    max_tokens: int = Field(default=512, ge=32)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0)
    rate_limit_rps: float = Field(default=20.0, gt=0.0)
    max_concurrency: int = Field(
        default=1, ge=1, le=64, description="How many samples are judged at the same time"
    )
    input_cost_per_1k_usd: float = Field(default=0.0025, ge=0.0)
    output_cost_per_1k_usd: float = Field(default=0.01, ge=0.0)
    # Saved verdicts to replay (used only when type == "recorded")
    verdicts_path: str = ""
    # Deterministic simulation controls (used only when type == "mock")
    seed: int = 42
    mock_noise_std: float = Field(default=0.18, ge=0.0)
    mock_overconfidence: float = Field(default=3.2, gt=0.0)
    mock_verbosity_bias: float = Field(default=0.35, ge=0.0)
    mock_position_bias: float = Field(default=0.12, ge=0.0, le=1.0)
    mock_quality_shift: float = Field(default=0.0)


class CalibrationConfig(BaseModel):
    """Calibration and confidence interval settings."""

    model_config = ConfigDict(extra="forbid")

    method: CalibrationMethod = "platt"
    n_folds: int = Field(default=5, ge=2, le=20)
    ece_bins: int = Field(default=10, ge=2, le=50)
    n_bootstrap: int = Field(default=1000, ge=100)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    seed: int = 42


class GateThresholds(BaseModel):
    """Configurable CI quality gate and regression thresholds."""

    model_config = ConfigDict(extra="forbid")

    min_accuracy: float = Field(default=0.75, ge=0.0, le=1.0)
    min_cohens_kappa: float = Field(default=0.45, ge=-1.0, le=1.0)
    max_ece: float = Field(default=0.15, ge=0.0, le=1.0)
    max_brier_score: float = Field(default=0.25, ge=0.0, le=1.0)
    max_position_flip_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    max_parse_error_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    max_accuracy_regression: float = Field(default=0.03, ge=0.0, le=1.0)
    max_kappa_regression: float = Field(default=0.05, ge=0.0, le=1.0)
    max_ece_regression: float = Field(default=0.05, ge=0.0, le=1.0)
    max_cost_usd: float = Field(default=5.0, ge=0.0)
    significance_alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    require_significant_regression: bool = True


class EvalConfig(BaseModel):
    """Top-level configuration for an evaluation or CI run."""

    model_config = ConfigDict(extra="forbid")

    run_name: str = "default-eval"
    mode: EvalMode = "pointwise"
    rubric_path: str = "rubrics/pointwise_chat_quality_v1.yaml"
    dataset_path: str = "datasets/mt_bench/pointwise.jsonl"
    split: str | None = Field(default=None, description="Judge only this split of the dataset")
    consistency_trials: int = Field(default=2, ge=1, le=10)
    check_position_swap: bool = True
    max_parse_errors: int = Field(default=5, ge=0)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    gates: GateThresholds = Field(default_factory=GateThresholds)
    log_level: str = "INFO"
    log_json: bool = False

    @model_validator(mode="after")
    def _recorded_verdicts_are_read_once(self) -> EvalConfig:
        """Replaying one saved verdict twice would look like perfect consistency."""
        if self.provider.type != "recorded":
            return self
        if not self.provider.verdicts_path:
            raise ValueError("provider.verdicts_path is required when provider.type is 'recorded'")
        if self.mode == "pairwise" and self.check_position_swap:
            raise ValueError("check_position_swap must be false with recorded verdicts")
        if self.mode == "pointwise" and self.consistency_trials != 1:
            raise ValueError("consistency_trials must be 1 with recorded verdicts")
        return self


def _lowercase_keys(node: Any, section: str = "") -> Any:
    """Return the YAML tree with lowercase keys, refusing a setting that is given twice."""
    if not isinstance(node, dict):
        return node
    result: dict[str, Any] = {}
    for key, value in node.items():
        name = str(key).lower()
        path = f"{section}.{name}" if section else name
        if name in result:
            raise ValueError(f"Setting '{path}' appears more than once with different letter case")
        result[name] = _lowercase_keys(value, path)
    return result


def load_config(path: str | Path) -> EvalConfig:
    """Load and validate an EvalConfig from a YAML file.

    Settings are written in capitals (`MIN_ACCURACY`) under lowercase sections (`gates`);
    lowercase settings are accepted too.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return EvalConfig.model_validate(_lowercase_keys(raw))
