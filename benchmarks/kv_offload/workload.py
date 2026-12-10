"""Deterministic seeded Poisson multi-turn trace generator for Suites A, B, and C."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import SuiteSpec


class TurnCohort(str, Enum):
    """Expected KV residency cohort for a multi-turn replay request."""

    COLD = "cold"
    TIER2_HOT = "tier2_hot"
    TIER3_WARM = "tier3_warm"


@dataclass(frozen=True, slots=True)
class WorkloadTurn:
    """Single deterministic replay turn in a multi-turn benchmark trace."""

    request_id: str
    session_id: int
    turn_index: int
    arrival_offset_s: float
    prompt_tokens: int
    max_output_tokens: int
    cohort: TurnCohort
    prompt_seed: int


def generate_workload_trace(
    suite: SuiteSpec,
    *,
    seed: int = 42,
    duration_seconds: float = 600.0,
    max_requests: int | None = None,
    hot_session_window: int | None = None,
) -> list[WorkloadTurn]:
    """Generate a reproducible Poisson-arrival multi-turn replay schedule.

    Sessions are cycled across ``suite.num_sessions`` distinct contexts so that
    once all sessions have been seeded once (``COLD``), revisiting a session
    outside ``hot_session_window`` (roughly the Tier 2 capacity in sessions)
    targets the ``TIER3_WARM`` cohort.
    """
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be > 0")
    if suite.target_arrival_rate_rps <= 0:
        raise ValueError("target_arrival_rate_rps must be > 0")

    rng = random.Random(seed)
    # Assign deterministic per-session unique prefix token length aligned to block_size.
    block = suite.model.block_size
    session_unique_tokens: list[int] = []
    for _ in range(suite.num_sessions):
        if suite.unique_tokens_min == suite.unique_tokens_max:
            u_tok = suite.unique_tokens_max
        else:
            raw = rng.randint(suite.unique_tokens_min, suite.unique_tokens_max)
            u_tok = (raw // block) * block
        session_unique_tokens.append(u_tok)

    # Estimate how many sessions fit concurrently in Tier 2 (~32 GiB) before spilling.
    if hot_session_window is None:
        avg_unique = sum(session_unique_tokens) / max(1, len(session_unique_tokens))
        bytes_per_session = max(1, int(avg_unique * suite.model.bytes_per_token))
        hot_session_window = max(1, (32 * 1024 * 1024 * 1024) // bytes_per_session)

    turns: list[WorkloadTurn] = []
    seen_turns: dict[int, int] = {}
    recent_lru: list[int] = []
    t = 0.0
    seq = 0

    while t < duration_seconds:
        if max_requests is not None and len(turns) >= max_requests:
            break
        # Seed every session round-robin first so cold population fills Tier 2 + Tier 3,
        # then sample uniformly across all sessions to drive sustained Tier 3 warm hits.
        sid = seq if seq < suite.num_sessions else rng.randrange(suite.num_sessions)

        turn_idx = seen_turns.get(sid, 0)
        seen_turns[sid] = turn_idx + 1

        if turn_idx == 0:
            cohort = TurnCohort.COLD
        elif sid in recent_lru[-hot_session_window:]:
            cohort = TurnCohort.TIER2_HOT
        else:
            cohort = TurnCohort.TIER3_WARM

        if sid in recent_lru:
            recent_lru.remove(sid)
        recent_lru.append(sid)

        prompt_tokens = (
            suite.shared_prefix_tokens + session_unique_tokens[sid] + (suite.template_tokens)
        )
        if prompt_tokens + suite.output_tokens > suite.model.max_seq_len:
            raise ValueError(
                f"Turn exceeds max_seq_len ({prompt_tokens + suite.output_tokens} > "
                f"{suite.model.max_seq_len})"
            )

        turns.append(
            WorkloadTurn(
                request_id=f"{suite.name}-s{sid:03d}-t{turn_idx:03d}-{seq:06d}",
                session_id=sid,
                turn_index=turn_idx,
                arrival_offset_s=t,
                prompt_tokens=prompt_tokens,
                max_output_tokens=suite.output_tokens,
                cohort=cohort,
                prompt_seed=(seed * 1_000_003) ^ (sid * 9_973) ^ turn_idx,
            )
        )
        seq += 1
        u = max(1e-12, rng.random())
        t += -math.log(u) / suite.target_arrival_rate_rps

    return turns


def synthesize_prompt_text(turn: WorkloadTurn, shared_prefix_tokens: int) -> str:
    """Create a deterministic synthetic prompt with shared prefix + session-unique body.

    Uses whitespace-separated short numeric tokens so BPE tokenizers map ~1 token per
    token-word deterministically while keeping the shared prefix byte-identical across
    every session and unique segments distinct per ``session_id``.
    """
    shared = " ".join(f"s{i % 251}" for i in range(min(shared_prefix_tokens, turn.prompt_tokens)))
    rem = max(0, turn.prompt_tokens - shared_prefix_tokens)
    unique = " ".join(f"u{turn.session_id}x{i % 997}" for i in range(rem))
    return f"{shared} {unique}".strip() if unique else shared
