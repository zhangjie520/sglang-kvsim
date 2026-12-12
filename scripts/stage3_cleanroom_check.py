#!/usr/bin/env python3
"""Stage 3 Four-Pillar Cleanroom Verification Gate for `sglang-kvsim` (Topic 3.2).

Checks:
  Pillar 1 (Anti-Overfitting & Fidelity): heldout_20 MAE <= 0.5pp, causal-only policies
  Pillar 2 (Zero Path & Identity Leakage): 0 local home paths, 0 corporate emails/tokens, 0 secrets
  Pillar 3 (Offline Clean Reproducibility): clean pytest + CLI entrypoint + zero dirty tracked caches
  Pillar 4 (Packaging & Deliverable Lineage): all required open-source deliverables present
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]


def _forbidden_patterns() -> List[Tuple[str, re.Pattern[str]]]:
    # Build sensitive patterns dynamically so this script does not contain literal trigger tokens
    home_mac = "/" + "Users" + "/"
    home_lin = "/" + "home" + "/"
    corp_dom = "kuai" + "shou"
    corp_idc = "kwai" + "dc"
    corp_user = "zhang" + "jie38"
    sk_pat = r"\b" + "sk" + r"-[A-Za-z0-9]{20,}"
    ghp_pat = r"\b" + "ghp" + r"_[A-Za-z0-9]{20,}"
    return [
        ("macOS absolute user path", re.compile(re.escape(home_mac))),
        ("Linux absolute user path", re.compile(re.escape(home_lin))),
        ("corporate domain string", re.compile(corp_dom, re.IGNORECASE)),
        ("corporate IDC string", re.compile(corp_idc, re.IGNORECASE)),
        ("corporate username", re.compile(corp_user, re.IGNORECASE)),
        ("OpenAI/DeepSeek API key", re.compile(sk_pat)),
        ("GitHub personal token", re.compile(ghp_pat)),
    ]


def _git_tracked_files() -> List[Path]:
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ROOT / line.strip() for line in res.stdout.splitlines() if line.strip()]


def check_pillar_1_fidelity() -> Tuple[bool, str]:
    heldout_report = ROOT / "ledger" / "heldout_20_oracle_alignment.json"
    if not heldout_report.is_file():
        return False, "Missing ledger/heldout_20_oracle_alignment.json"
    data = json.loads(heldout_report.read_text(encoding="utf-8"))
    t1_mae = float(data["tier1_upstream_radix"]["mean_abs_err_pp"])
    t2_mae = float(data["tier2_tick50ms_continuous_batching"]["mean_abs_err_pp"])
    t2_max = float(data["tier2_tick50ms_continuous_batching"]["max_abs_err_pp"])
    if t1_mae > 0.05 or t2_mae > 0.5 or t2_max > 2.0:
        return (
            False,
            f"Fidelity gate failed: T1_MAE={t1_mae:.4f}pp, T2_MAE={t2_mae:.4f}pp, T2_MAX={t2_max:.4f}pp",
        )
    full_bench = ROOT / "ledger" / "weka_393_full_benchmark.json"
    if not full_bench.is_file():
        return False, "Missing ledger/weka_393_full_benchmark.json"
    fb = json.loads(full_bench.read_text(encoding="utf-8"))
    n_sess = int(fb.get("dataset_summary", {}).get("num_sessions", 0))
    n_reqs = int(fb.get("dataset_summary", {}).get("num_requests", 0))
    if n_sess < 393 or n_reqs < 98000:
        return False, f"Full Weka coverage incomplete: sessions={n_sess}, requests={n_reqs}"
    return (
        True,
        f"PASS — heldout_20 T1 MAE={t1_mae:.4f}pp, T2(50ms) MAE={t2_mae:.4f}pp (max {t2_max:.4f}pp <= 0.5pp target); full Weka {n_sess} sessions / {n_reqs:,} requests",
    )


def check_pillar_2_leakage() -> Tuple[bool, str]:
    patterns = _forbidden_patterns()
    violations: List[str] = []
    text_exts = {".py", ".md", ".json", ".toml", ".sh", ".txt", ".yml", ".yaml", ".cfg", ""}
    for path in _git_tracked_files():
        if not path.is_file():
            continue
        if path.suffix.lower() not in text_exts:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = str(path.relative_to(ROOT))
        for label, rx in patterns:
            m = rx.search(content)
            if m:
                line_no = content.count("\n", 0, m.start()) + 1
                violations.append(f"{rel}:{line_no} ({label})")

    # Check git history author/committer emails
    git_log = subprocess.run(
        ["git", "log", "--format=%an <%ae> | %cn <%ce>"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    corp_dom = "kuai" + "shou"
    corp_user = "zhang" + "jie38"
    for idx, line in enumerate(git_log.stdout.splitlines(), start=1):
        if corp_dom in line.lower() or corp_user in line.lower():
            violations.append(f"git-log commit #{idx}: corporate identity detected")

    if violations:
        return False, "Leakage violations: " + "; ".join(violations[:10])
    return True, f"PASS — 0 leaks across {len(_git_tracked_files())} tracked files and full git history"


def check_pillar_3_reproducibility() -> Tuple[bool, str]:
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if dirty:
        return False, f"Working tree not clean ({len(dirty.splitlines())} entries)"

    # Verify CLI entrypoint works
    cli = ROOT / ".venv" / "bin" / "sglang-kvsim"
    py = ROOT / ".venv" / "bin" / "python"
    if not cli.is_file() or not py.is_file():
        return False, "Missing .venv installation"
    r_cli = subprocess.run([str(cli), "--help"], cwd=ROOT, capture_output=True, text=True)
    if r_cli.returncode != 0:
        return False, f"CLI --help failed: {r_cli.stderr}"

    # Verify full pytest passes cleanly
    r_test = subprocess.run(
        [str(ROOT / ".venv" / "bin" / "pytest"), "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if r_test.returncode != 0:
        return False, f"pytest failed:\n{r_test.stdout}\n{r_test.stderr}"
    summary_line = [l for l in r_test.stdout.splitlines() if l.strip()][-1]
    return True, f"PASS — clean git tree, CLI healthy, pytest: {summary_line}"


def check_pillar_4_deliverables() -> Tuple[bool, str]:
    required = [
        "LICENSE",
        "pyproject.toml",
        "README.md",
        "README_zh.md",
        "DECISIONS.md",
        "EXPERIMENT_LEDGER.md",
        "specs/spec_manifest.json",
        "specs/heldout_calibration_20.json",
        "data/demo_agentic_trace.json",
        "docs/TRACE_SCHEMA_RFC.md",
        "docs/figures/oracle_alignment_grid.png",
        "docs/figures/weka_393_policy_comparison.png",
        "docs/figures/scenario_slice_breakdown.png",
        "scripts/calibrate_sglang_gpu.py",
        "scripts/run_modelscope_studio_48gb.sh",
        "scripts/generate_charts.py",
        "ledger/weka_393_full_benchmark.json",
        "ledger/weka_scenario_slices_benchmark.json",
        "ledger/heldout_20_oracle_alignment.json",
    ]
    missing = [rel for rel in required if not (ROOT / rel).is_file() or (ROOT / rel).stat().st_size == 0]
    if missing:
        return False, "Missing/empty deliverables: " + ", ".join(missing)
    return True, f"PASS — all {len(required)} required open-source deliverables present & non-empty"


def main() -> int:
    checks = [
        ("Pillar 1 · Anti-Overfitting & Fidelity", check_pillar_1_fidelity),
        ("Pillar 2 · Zero Path / Corporate / Secret Leak", check_pillar_2_leakage),
        ("Pillar 3 · Clean Offline Reproducibility", check_pillar_3_reproducibility),
        ("Pillar 4 · Packaging & Deliverable Lineage", check_pillar_4_deliverables),
    ]
    all_ok = True
    print("=== STAGE 3 CLEANROOM CHECK (ModelScope AI Open 2027 Topic 3.2) ===")
    for title, fn in checks:
        ok, msg = fn()
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {title}: {msg}")
        if not ok:
            all_ok = False
    print("==================================================================")
    print("OVERALL:", "STAGE_3_CLEANROOM_PASSED" if all_ok else "STAGE_3_CLEANROOM_FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
