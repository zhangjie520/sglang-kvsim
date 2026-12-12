"""SGLang Agentic KV Cache Simulator, Trace Suite, HiSim Adapter & Closed-Loop Replayer."""

from sglang_kvsim.agentic_policies import (
    BeladyRooflineResult,
    compute_belady_roofline,
    register_agentic_policies,
)
from sglang_kvsim.evaluator import PolicyGridEvaluator, PolicyGridReport
from sglang_kvsim.hisim_adapter import (
    AgenticHisimDataset,
    HisimKVBenchRunner,
    export_hisim_collection_jsonl,
    from_hisim_collection_jsonl,
)
from sglang_kvsim.radix_sim import (
    RadixCacheSimulator,
    SimConfig,
    SimulationResult,
    register_eviction_policy,
    simulate_dataset,
)
from sglang_kvsim.replayer import (
    ClosedLoopReplayer,
    ReplaySummary,
    calibrate_against_server,
    create_mock_sglang_app,
    scrape_sglang_metrics,
)
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn
from sglang_kvsim.slicer import (
    generate_demo_fixture,
    profile_weka_corpus,
    select_scenario_slices,
)
from sglang_kvsim.weka_adapter import iter_weka_sessions, load_weka_traces

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AgenticHisimDataset",
    "BeladyRooflineResult",
    "ClosedLoopReplayer",
    "HisimKVBenchRunner",
    "PolicyGridEvaluator",
    "PolicyGridReport",
    "RadixCacheSimulator",
    "ReplaySummary",
    "SimConfig",
    "SimulationResult",
    "TraceDataset",
    "TraceSession",
    "TraceTurn",
    "calibrate_against_server",
    "compute_belady_roofline",
    "create_mock_sglang_app",
    "export_hisim_collection_jsonl",
    "from_hisim_collection_jsonl",
    "generate_demo_fixture",
    "iter_weka_sessions",
    "load_weka_traces",
    "profile_weka_corpus",
    "register_agentic_policies",
    "register_eviction_policy",
    "scrape_sglang_metrics",
    "select_scenario_slices",
    "simulate_dataset",
]
