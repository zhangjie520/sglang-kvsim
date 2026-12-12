"""Official Topic 3.2 4-policy x N-capacity evaluator & error attribution engine."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sglang_kvsim.radix_sim import SimConfig, SimulationResult, simulate_dataset
from sglang_kvsim.schema import TraceDataset

DEFAULT_POLICIES: Tuple[str, ...] = ("lru", "slru", "tlru", "priority")


@dataclass
class GridCellResult:
    """Single `(policy, capacity_tokens)` cell in the official evaluation grid."""

    policy: str
    capacity_tokens: int
    sim_hit_rate: float
    ref_hit_rate: Optional[float]
    abs_err_pp: Optional[float]
    total_input_tokens: int
    total_cached_tokens: int
    total_recompute_tokens: int
    total_evicted_tokens: int
    overflow_events: int
    mean_request_hit_rate: float = 0.0
    recompute_savings_vs_lru_pct: Optional[float] = None


@dataclass
class SessionAttribution:
    """Per-session hit-rate and error summary to surface hard traces."""

    session_id: str
    num_requests: int
    subagent_requests: int
    total_input_tokens: int
    sim_hit_rate: float
    ref_hit_rate: Optional[float] = None
    abs_err_pp: Optional[float] = None


@dataclass
class PolicyGridReport:
    """Full policy x capacity benchmark report with Topic 3.2 acceptance verdicts."""

    cells: List[GridCellResult]
    mean_abs_err_pp: Optional[float]
    max_abs_err_pp: Optional[float]
    passes_official_gate: Optional[bool]
    excellent_official_gate: Optional[bool]
    award_target_gate: Optional[bool] = None
    per_policy_mae_pp: Dict[str, float] = field(default_factory=dict)
    hardest_sessions: List[SessionAttribution] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out


class PolicyGridEvaluator:
    """Runs Topic 3.2's `(policy x capacity)` sweep and computes official MAE gates."""

    def __init__(
        self,
        *,
        policies: Sequence[str] = DEFAULT_POLICIES,
        capacities_tokens: Sequence[int] = (65_536, 131_072, 262_144, 524_288),
        page_size: int = 64,
        tlru_threshold_tokens: int = 65_536,
        tlru_next_prompt_estimate_tokens: int = 4_096,
        slru_protected_threshold: int = 2,
        include_output_kv: bool = False,
        match_max_minus_one: bool = True,
        lifecycle_mode: str = "continuous_batching",
        chunked_prefill_size: int = 8_192,
        decode_alloc_steps: int = 0,
        enable_admission_queue: bool = False,
        policy_params: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.policies = tuple(policies)
        self.capacities_tokens = tuple(capacities_tokens)
        self.page_size = page_size
        self.tlru_threshold_tokens = tlru_threshold_tokens
        self.tlru_next_prompt_estimate_tokens = tlru_next_prompt_estimate_tokens
        self.slru_protected_threshold = slru_protected_threshold
        self.include_output_kv = include_output_kv
        self.match_max_minus_one = match_max_minus_one
        self.lifecycle_mode = lifecycle_mode
        self.chunked_prefill_size = chunked_prefill_size
        self.decode_alloc_steps = decode_alloc_steps
        self.enable_admission_queue = enable_admission_queue
        self.policy_params = policy_params or {}

    def build_config(self, policy: str, capacity_tokens: int) -> SimConfig:
        return SimConfig(
            capacity_tokens=capacity_tokens,
            eviction_policy=policy,
            page_size=self.page_size,
            slru_protected_threshold=self.slru_protected_threshold,
            tlru_threshold_tokens=self.tlru_threshold_tokens,
            tlru_next_prompt_estimate_tokens=self.tlru_next_prompt_estimate_tokens,
            include_output_kv=self.include_output_kv,
            match_max_minus_one=self.match_max_minus_one,
            lifecycle_mode=self.lifecycle_mode,
            chunked_prefill_size=self.chunked_prefill_size,
            decode_alloc_steps=self.decode_alloc_steps,
            enable_admission_queue=self.enable_admission_queue,
            policy_params=dict(self.policy_params.get(policy, {})),
        )

    def evaluate(
        self,
        dataset: TraceDataset,
        reference_hit_rates: Optional[Dict[Tuple[str, int], float]] = None,
        *,
        top_k_sessions: int = 5,
        collect_session_attribution: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PolicyGridReport:
        """Simulate all `(policy, capacity)` cells and compare against optional reference rates."""
        cells: List[GridCellResult] = []
        session_accum: Dict[str, List[Tuple[float, int, int, int]]] = {}
        lru_recompute_by_cap: Dict[int, int] = {}

        for policy in self.policies:
            for cap in self.capacities_tokens:
                cfg = self.build_config(policy, cap)
                res: SimulationResult = simulate_dataset(
                    dataset, cfg, collect_per_request=collect_session_attribution
                )
                if policy.lower() == "lru":
                    lru_recompute_by_cap[cap] = res.total_recompute_tokens

                ref = (
                    reference_hit_rates.get((policy, cap))
                    if reference_hit_rates is not None
                    else None
                )
                err_pp = abs(res.prefix_cache_hit_rate - ref) * 100.0 if ref is not None else None
                cells.append(
                    GridCellResult(
                        policy=policy,
                        capacity_tokens=cap,
                        sim_hit_rate=res.prefix_cache_hit_rate,
                        ref_hit_rate=ref,
                        abs_err_pp=err_pp,
                        total_input_tokens=res.total_input_tokens,
                        total_cached_tokens=res.total_cached_tokens,
                        total_recompute_tokens=res.total_recompute_tokens,
                        total_evicted_tokens=res.total_evicted_tokens,
                        overflow_events=res.capacity_overflow_events,
                        mean_request_hit_rate=res.mean_request_hit_rate,
                    )
                )

                if collect_session_attribution:
                    per_sess: Dict[str, List[int]] = {}
                    for rec in res.per_request:
                        bucket = per_sess.setdefault(rec.session_id, [0, 0, 0, 0])
                        bucket[0] += rec.input_tokens
                        bucket[1] += rec.matched_tokens
                        bucket[2] += 1
                        bucket[3] += 1 if rec.subagent_id is not None else 0
                    for sid, (s_in, s_hit, n_req, n_sub) in per_sess.items():
                        s_rate = (s_hit / s_in) if s_in > 0 else 0.0
                        session_accum.setdefault(sid, []).append((s_rate, s_in, n_req, n_sub))

        # Populate recompute savings vs LRU baseline for each capacity
        for cell in cells:
            base_recomp = lru_recompute_by_cap.get(cell.capacity_tokens)
            if base_recomp and base_recomp > 0:
                cell.recompute_savings_vs_lru_pct = (
                    (base_recomp - cell.total_recompute_tokens) / base_recomp * 100.0
                )

        errs = [c.abs_err_pp for c in cells if c.abs_err_pp is not None]
        per_policy_mae: Dict[str, float] = {}
        if errs:
            mean_err = sum(errs) / len(errs)
            max_err = max(errs)
            passes = mean_err <= 2.0 and max_err <= 5.0
            excellent = mean_err <= 1.0 and max_err <= 5.0
            award = mean_err <= 0.5 and max_err <= 2.0
            for p in self.policies:
                p_errs = [
                    c.abs_err_pp for c in cells if c.policy == p and c.abs_err_pp is not None
                ]
                if p_errs:
                    per_policy_mae[p] = sum(p_errs) / len(p_errs)
        else:
            mean_err = None
            max_err = None
            passes = None
            excellent = None
            award = None

        hardest: List[SessionAttribution] = []
        for sid, entries in session_accum.items():
            avg_rate = sum(e[0] for e in entries) / len(entries)
            _, s_in, n_req, n_sub = entries[0]
            hardest.append(
                SessionAttribution(
                    session_id=sid,
                    num_requests=n_req,
                    subagent_requests=n_sub,
                    total_input_tokens=s_in,
                    sim_hit_rate=avg_rate,
                )
            )
        hardest.sort(key=lambda s: s.sim_hit_rate)

        return PolicyGridReport(
            cells=cells,
            mean_abs_err_pp=mean_err,
            max_abs_err_pp=max_err,
            passes_official_gate=passes,
            excellent_official_gate=excellent,
            award_target_gate=award,
            per_policy_mae_pp=per_policy_mae,
            hardest_sessions=hardest[:top_k_sessions],
            metadata=dict(metadata or {}),
        )
