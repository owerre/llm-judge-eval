"""Deterministic offline mock judge provider for reproducible CI and statistical validation."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from llm_judge_eval.config import ProviderConfig
from llm_judge_eval.providers.base import JudgeCompletion, estimate_cost_usd
from llm_judge_eval.schemas import UsageStats


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class MockJudgeProvider:
    """Reproducible offline judge that models realistic noise, overconfidence, and bias.

    Designed for CI evaluation harnesses and calibration tests without paid API calls.
    Uses deterministic hashing of (seed, sample_id, trial, swap) so runs are 100% reproducible.
    """

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config

    @property
    def name(self) -> str:
        return "mock"

    @property
    def model(self) -> str:
        return self._config.model

    def _rng_for(self, key: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{self._config.seed}:{key}".encode()).digest()
        seed_int = int.from_bytes(digest[:8], "big")
        return np.random.default_rng(seed_int)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> JudgeCompletion:
        meta = metadata or {}
        mode = str(meta.get("mode", "pointwise"))
        sample_id = str(meta.get("sample_id", "unknown"))
        trial = int(meta.get("trial", 0))
        swap = bool(meta.get("swap", False))

        rng = self._rng_for(f"{mode}:{sample_id}:{trial}:{swap}")
        prompt_tokens = max(40, (len(system_prompt) + len(user_prompt)) // 4)

        if mode == "pairwise":
            payload = self._simulate_pairwise(meta, swap=swap, rng=rng)
        else:
            payload = self._simulate_pointwise(meta, rng=rng)

        content = json.dumps(payload)
        completion_tokens = max(20, len(content) // 4)
        latency_ms = float(round(12.0 + rng.uniform(2.0, 18.0), 2))
        cost = estimate_cost_usd(
            prompt_tokens,
            completion_tokens,
            self._config.input_cost_per_1k_usd,
            self._config.output_cost_per_1k_usd,
        )
        return JudgeCompletion(
            content=content,
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
                estimated_cost_usd=round(cost, 6),
            ),
        )

    def _simulate_pointwise(
        self,
        meta: dict[str, Any],
        *,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        human_score = float(meta.get("human_score", 3.0))
        response_len = int(meta.get("response_length", 180))
        # Verbosity bias: responses longer than ~220 chars receive a small upward bias.
        length_z = (response_len - 220.0) / 220.0
        verbosity_effect = self._config.mock_verbosity_bias * max(-0.5, min(1.5, length_z))

        noise = float(rng.normal(0.0, self._config.mock_noise_std))
        latent = human_score + verbosity_effect + self._config.mock_quality_shift + noise
        raw_score = float(np.clip(round(latent, 2), 1.0, 5.0))

        # Overconfident probability centered at score 3.2 (simulates miscalibrated LLM judges)
        logit = self._config.mock_overconfidence * (latent - 3.15)
        prob = round(_sigmoid(logit), 4)
        return {
            "score": raw_score,
            "pass_probability": prob,
            "rationale": (
                f"Evaluated groundedness and rubric alignment (score={raw_score:.2f}, "
                f"p_pass={prob:.3f})."
            ),
        }

    def _simulate_pairwise(
        self,
        meta: dict[str, Any],
        *,
        swap: bool,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        human_pref = str(meta.get("human_preference", "tie"))
        len_a = int(meta.get("response_a_length", 180))
        len_b = int(meta.get("response_b_length", 180))

        # True preference expressed in displayed slot order (first vs second)
        if human_pref == "A":
            true_slot_margin = -1.2 if swap else 1.2
        elif human_pref == "B":
            true_slot_margin = 1.2 if swap else -1.2
        else:
            true_slot_margin = 0.0

        # Displayed lengths for slot A (first) and slot B (second)
        disp_len_a = len_b if swap else len_a
        disp_len_b = len_a if swap else len_b
        len_adv = (disp_len_a - disp_len_b) / 300.0

        # Position bias nudges toward slot A (first presented response)
        pos_nudge = self._config.mock_position_bias * 2.5
        margin = (
            true_slot_margin
            + pos_nudge
            + self._config.mock_verbosity_bias * len_adv
            + self._config.mock_quality_shift
            + float(rng.normal(0.0, self._config.mock_noise_std))
        )

        if abs(margin) < 0.25:
            winner = "tie"
            conf = round(0.5 + abs(margin) * 0.4, 4)
        elif margin > 0:
            winner = "A"
            conf = round(_sigmoid(self._config.mock_overconfidence * margin), 4)
        else:
            winner = "B"
            conf = round(_sigmoid(self._config.mock_overconfidence * abs(margin)), 4)

        return {
            "winner": winner,
            "confidence": conf,
            "rationale": f"Selected {winner} based on rubric fidelity and clarity.",
        }
