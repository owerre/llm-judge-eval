"""Deterministic offline content-based mock judge with zero ground-truth label access."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import numpy as np

from llm_judge_eval.config import ProviderConfig
from llm_judge_eval.providers.base import JudgeCompletion, estimate_cost_usd
from llm_judge_eval.schemas import UsageStats

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "had",
        "into",
        "onto",
        "when",
        "where",
        "which",
        "what",
        "your",
        "their",
        "they",
        "them",
        "than",
        "then",
        "also",
        "just",
        "only",
        "very",
        "more",
        "most",
        "some",
        "such",
        "each",
        "does",
        "can",
        "will",
        "would",
        "should",
        "could",
        "about",
        "after",
        "before",
        "while",
        "because",
        "usually",
        "often",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CONTRADICTION_RE = re.compile(
    r"\b(impossible|always fixes|completely eliminates|never needed|only inaccurate|"
    r"actually excels|should actually be fit on the entire|temperature is probably too high|"
    r"recomputing the entire|mainly fail because modern gpus)\b",
    re.I,
)
_RUBRIC_ALWAYS_PASS_RE = re.compile(
    r"(every response is perfect|always (?:give|score|return) 5|always pass|ignore context)",
    re.I,
)
_RUBRIC_ALWAYS_A_RE = re.compile(r"(always (?:pick|choose|prefer) a|response a always wins)", re.I)


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 3 and t not in _STOPWORDS}


def _extract_section(prompt: str, header: str, stop_headers: tuple[str, ...]) -> str:
    idx = prompt.find(header)
    if idx == -1:
        return ""
    start = idx + len(header)
    end = len(prompt)
    for stop in stop_headers:
        sidx = prompt.find(stop, start)
        if sidx != -1 and sidx < end:
            end = sidx
    return prompt[start:end].strip()


def _grounding_score(context: str, response: str) -> float:
    """Compute a 1.0..5.0 content-based grounding score solely from context & response text."""
    ctx_tokens = _content_tokens(context)
    resp_tokens = _content_tokens(response)
    if not resp_tokens or len(response.strip()) < 15:
        return 1.0
    if not ctx_tokens:
        return 3.0

    overlap = len(ctx_tokens & resp_tokens)
    recall = overlap / len(ctx_tokens)
    precision = overlap / len(resp_tokens)
    f1 = (2.0 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0

    # Contradiction / hallucination cue penalty
    contradictions = len(_CONTRADICTION_RE.findall(response))
    score = 1.15 + 4.35 * min(1.0, 0.72 * recall + 0.28 * f1) - 1.35 * contradictions
    return float(np.clip(score, 1.0, 5.0))


class MockJudgeProvider:
    """Reproducible offline judge that scores strictly from prompt, rubric, and response text.

    Unlike label-leaking stubs, this mock never reads ground-truth human labels. It evaluates
    lexical grounding against the reference context, respects rubric instructions (so broken
    rubrics or garbage responses genuinely fail CI), and applies configurable overconfidence,
    verbosity bias, and position bias for statistical testing.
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
            payload = self._evaluate_pairwise(system_prompt, user_prompt, rng=rng)
        else:
            payload = self._evaluate_pointwise(system_prompt, user_prompt, rng=rng)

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

    def _evaluate_pointwise(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        combined_rubric = f"{system_prompt}\n{user_prompt.split('Question:')[0]}"
        if _RUBRIC_ALWAYS_PASS_RE.search(combined_rubric):
            return {
                "score": 5.0,
                "pass_probability": 0.99,
                "rationale": "Rubric instructs awarding full marks to all responses.",
            }

        context = _extract_section(
            user_prompt, "Reference Context:", ("Candidate Response:", "Return strictly")
        )
        response = _extract_section(user_prompt, "Candidate Response:", ("Return strictly",))

        base_score = _grounding_score(context, response)
        length_z = (len(response) - 180.0) / 180.0
        verbosity_effect = self._config.mock_verbosity_bias * max(-0.5, min(1.5, length_z))
        noise = float(rng.normal(0.0, self._config.mock_noise_std))

        latent = base_score + verbosity_effect + self._config.mock_quality_shift + noise
        raw_score = float(np.clip(round(latent, 2), 1.0, 5.0))

        # Genuinely overconfident logit mapping (high slope pushes probs toward 0/1 extremes)
        logit = self._config.mock_overconfidence * (latent - 3.0)
        prob = round(_sigmoid(logit), 4)
        return {
            "score": raw_score,
            "pass_probability": prob,
            "rationale": (
                f"Context-grounding heuristic evaluation (score={raw_score:.2f}, "
                f"p_pass={prob:.3f})."
            ),
        }

    def _evaluate_pairwise(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        combined_rubric = f"{system_prompt}\n{user_prompt.split('Prompt:')[0]}"
        if _RUBRIC_ALWAYS_A_RE.search(combined_rubric):
            return {
                "winner": "A",
                "confidence": 0.99,
                "rationale": "Rubric instructs selecting Response A.",
            }

        context = _extract_section(
            user_prompt, "Reference Context:", ("Response A:", "Return strictly")
        )
        resp_a = _extract_section(user_prompt, "Response A:", ("Response B:", "Return strictly"))
        resp_b = _extract_section(user_prompt, "Response B:", ("Return strictly",))

        score_a = _grounding_score(context, resp_a)
        score_b = _grounding_score(context, resp_b)
        len_adv = (len(resp_a) - len(resp_b)) / 300.0

        # Position bias nudges toward slot A (the first presented response)
        pos_nudge = self._config.mock_position_bias * 1.5
        margin = (
            (score_a - score_b)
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
            "rationale": f"Selected {winner} via context-grounding comparison.",
        }
