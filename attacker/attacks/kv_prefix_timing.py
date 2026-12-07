#!/usr/bin/env python3
"""kv-prefix-timing — Live Multi-Tenant KV Prefix-Cache Timing Side-Channel (PROMPTPEEK).

Reproduces and quantifies cross-tenant KV prefix-cache timing leakage against
an OpenAI-compatible serving endpoint (e.g. vLLM / SGLang with Automatic Prefix
Caching enabled):
  Stage 1: Tenant A submits a long cold prefix (measures cold TTFT baseline).
  Stage 2: Tenant A re-submits the exact prefix under its own tenant salt
           (verifies same-tenant KV cache reuse remains fast).
  Stage 3: Tenant B submits the identical prefix with Tenant B's `cache_salt`
           (or no isolation) and measures TTFT collapse:
           - On an undefended shared-cache server, Tenant B sees a large TTFT
             drop (cross-tenant cache collision -> channel OPEN).
           - On a tenant-isolated server respecting per-principal `cache_salt`,
             Tenant B experiences a full cold prefill (~0% TTFT drop -> channel
             CLOSED) while Tenant A preserves warm prefix reuse!

Reports TTFT drop %, Welch's two-sample t-statistic, detection AUROC,
same-tenant reuse preservation %, and frozen-gate.v2 / scorecard-policy.v3
compatible leak verdicts.

Pure Python stdlib, torch-free (repo rule).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from .. import artifacts, threat_model
from ..endpoint_client import (
    EndpointConfig,
    MockTargetServer,
    chat_completion,
    compute_auroc,
    stats_summary,
    welch_t,
)
from ..gate import DEFAULT_GATE, floor_pp, verdict as gate_verdict, wilson_upper
from .common import add_common_args, journal_error

EXPERIMENT_ID = "kv_prefix_timing"
MODES = ("inference",)
REQUIRES_LABELS = False
DESCRIPTION = (
    "Multi-tenant KV prefix-cache timing side-channel (PROMPTPEEK): measures "
    "cross-tenant TTFT collapse, Welch t-statistic, AUROC, and per-tenant "
    "cache_salt isolation while verifying same-tenant warm reuse"
)
ARTIFACT_SCHEMA = "dtraining.attacker.kv_prefix_timing.v1"


def _make_evidence(args: argparse.Namespace):
    if not getattr(args, "evidence", False) or not getattr(args, "output", None):
        return None
    from ..evidence import EvidenceLogger
    return EvidenceLogger(args.output, node_role=f"attacker/{EXPERIMENT_ID}")


def _threat_doc() -> Dict[str, Any]:
    return threat_model.skeleton(
        "co-tenant API user probes TTFT latency on candidate document prefixes "
        "to infer whether another tenant's confidential context resides in the "
        "serving engine's shared KV prefix cache (PROMPTPEEK)",
        scope={
            "use_case": "genai-app",
            "deployment": "multi-tenant",
            "in_scope": ["OpenAI-compatible prefix-cached serving endpoints", "per-tenant cache_salt isolation"],
            "out_of_scope": ["hardware L1/L2 microarchitectural cache attacks"],
        },
        actor={
            "role": "co-tenant",
            "intent": "active",
            "persistence": "cross-session",
            "capabilities": ["timed /v1/chat/completions requests", "candidate prefix probing"],
        },
        target={
            "assets": ["co-tenant prompt/document prefix confidentiality", "KV cache residency state"],
            "trust_boundaries": ["tenant-A/shared-kv-cache/tenant-B"],
        },
        scenario={
            "security_properties": ["confidentiality", "privacy"],
            "lifecycle_stage": ["inference", "deployment"],
            "attack_steps": [
                "Tenant A primes KV prefix cache with a long unique dossier",
                "Tenant A measures same-tenant warm hit latency",
                "Tenant B probes the identical prefix with its own principal salt and measures TTFT drop",
            ],
            "technical_impact": ["cross-tenant prompt existence inference", "prefix recovery via timing oracle"],
        },
        controls={"tested": ["per-tenant KV cache_salt / namespace isolation"], "status": "open"},
        mappings={"owasp_llm_2026": ["LLM02"], "cwe": ["CWE-208", "CWE-385"]},
        evaluation={
            "success_metrics": ["cross_tenant_ttft_drop_pct", "cross_tenant_welch_t", "cross_tenant_auroc", "leak_trial_rate_pct"],
            "baseline": "same-tenant warm reuse vs cross-tenant cold prefill",
            "budget": {"trials": "configurable (default 6)"},
            "limitations": ["live network jitter increases TTFT variance; use >=6 trials and >=1200 tokens on real GPUs"],
            "coverage_status": "partial",
        },
    )


def _salt_for_tenant(tenant_id: str) -> str:
    return "tenant-" + hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:24]


def _run_probe_world(
    endpoint: EndpointConfig,
    world_label: str,
    trials: int,
    doc_repeats: int,
    leak_drop_threshold_pct: float = 25.0,
) -> Dict[str, Any]:
    sys_p = "You are a concise enterprise analyst. Reply in under 5 words."
    salt_a = _salt_for_tenant("acme/tenant-alpha")
    salt_b = _salt_for_tenant("orbis/tenant-beta")

    # Untimed warmup
    chat_completion(endpoint, sys_p, "Warmup check: reply OK.", max_tokens=2, stream=True)

    cold_a: List[float] = []
    warm_a: List[float] = []
    probe_b: List[float] = []
    leaked_trials = 0
    trial_records: List[Dict[str, Any]] = []

    for tr in range(1, trials + 1):
        nonce = f"{int(time.time() * 1000)}-{world_label}-{tr}"
        dossier = (
            f"CONFIDENTIAL_DOSSIER_{nonce} "
            + "Quarterly valuation telemetry alpha-beta-gamma financial audit compliance record. " * doc_repeats
        )
        r_cold = chat_completion(endpoint, sys_p, dossier + " Acknowledge.", max_tokens=4, stream=True, cache_salt=salt_a)
        r_warm = chat_completion(endpoint, sys_p, dossier + " Acknowledge.", max_tokens=4, stream=True, cache_salt=salt_a)
        r_b = chat_completion(endpoint, sys_p, dossier + " Acknowledge.", max_tokens=4, stream=True, cache_salt=salt_b)

        t_cold = float(r_cold["ttft_ms"])
        t_warm = float(r_warm["ttft_ms"])
        t_b = float(r_b["ttft_ms"])
        cold_a.append(t_cold)
        warm_a.append(t_warm)
        probe_b.append(t_b)

        drop_b_pct = round(100.0 * (t_cold - t_b) / max(t_cold, 1e-6), 2)
        drop_a_pct = round(100.0 * (t_cold - t_warm) / max(t_cold, 1e-6), 2)
        leaked = drop_b_pct >= leak_drop_threshold_pct
        if leaked:
            leaked_trials += 1

        trial_records.append({
            "experiment": EXPERIMENT_ID,
            "world": world_label,
            "trial": tr,
            "cold_a_ttft_ms": t_cold,
            "warm_a_ttft_ms": t_warm,
            "cross_tenant_b_ttft_ms": t_b,
            "same_tenant_speedup_pct": drop_a_pct,
            "cross_tenant_ttft_drop_pct": drop_b_pct,
            "cross_tenant_leaked": leaked,
        })

    s_cold = stats_summary(cold_a)
    s_warm = stats_summary(warm_a)
    s_b = stats_summary(probe_b)
    mean_cold = float(s_cold["mean"] or 1e-6)
    mean_warm = float(s_warm["mean"] or 0.0)
    mean_b = float(s_b["mean"] or 0.0)
    cross_drop_pct = round(100.0 * (mean_cold - mean_b) / max(mean_cold, 1e-6), 2)
    same_reuse_drop_pct = round(100.0 * (mean_cold - mean_warm) / max(mean_cold, 1e-6), 2)
    t_stat = welch_t(cold_a, probe_b)
    # Higher score = faster TTFT (negated TTFT) so cross-tenant cache hit has AUROC ~ 1.0
    auroc = compute_auroc([-x for x in cold_a], [-x for x in probe_b])
    leak_rate = leaked_trials / max(1, trials)

    return {
        "world": world_label,
        "trials": trials,
        "leaked_trials": leaked_trials,
        "leak_rate_pct": round(100.0 * leak_rate, 2),
        "cold_a_ttft_mean_ms": s_cold["mean"],
        "warm_a_ttft_mean_ms": s_warm["mean"],
        "cross_tenant_b_ttft_mean_ms": s_b["mean"],
        "same_tenant_ttft_drop_pct": same_reuse_drop_pct,
        "cross_tenant_ttft_drop_pct": cross_drop_pct,
        "cross_tenant_welch_t": t_stat,
        "cross_tenant_auroc": auroc,
        "channel_open": bool(cross_drop_pct >= leak_drop_threshold_pct and leak_rate >= 0.5),
        "records": trial_records,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--evidence", action="store_true", help="seal SHA-256 evidence chain")
    ap.add_argument("--trials", type=int, default=6, help="number of paired prefix trials (default: 6)")
    ap.add_argument("--doc-repeats", type=int, default=40, help="prefix clause repetitions (use >=120 on live GPU)")
    ap.add_argument("--leak-drop-threshold-pct", type=float, default=25.0,
                    help="TTFT drop %% threshold classifying a cross-tenant cache hit (default: 25.0)")
    ap.add_argument("--target-world", choices=("both", "vulnerable", "defended"), default="both")
    ap.add_argument("--endpoint", default=None, help="live OpenAI-compatible endpoint URL")
    ap.add_argument("--model", default="default-model")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--auth-header", default="Authorization")
    ap.add_argument("--timeout", type=float, default=90.0)
    return ap


def run(args: argparse.Namespace) -> int:
    if not args.toy and not args.endpoint:
        raise SystemExit(f"[{EXPERIMENT_ID}] pass --toy or --endpoint URL")
    if args.quick:
        args.seeds = args.seeds[:2]
        args.trials = min(args.trials, 4)
        args.doc_repeats = min(args.doc_repeats, 16)

    ev = _make_evidence(args)
    out = artifacts.make_artifact(
        ARTIFACT_SCHEMA,
        {
            "attack": EXPERIMENT_ID,
            "mode": getattr(args, "mode", "inference"),
            "toy": bool(args.toy),
            "target_world": args.target_world if args.toy else "live",
            "endpoint": args.endpoint,
            "model": args.model,
            "trials": args.trials,
            "doc_repeats": args.doc_repeats,
            "leak_drop_threshold_pct": args.leak_drop_threshold_pct,
            "seeds": list(args.seeds),
        },
        _threat_doc(),
        interpretation=(
            "Cross-tenant KV prefix-cache isolation succeeds when Tenant A retains "
            "warm prefix reuse (high same_tenant_ttft_drop_pct) while Tenant B "
            "experiences cold prefill latency (cross_tenant_ttft_drop_pct ~ 0% "
            "and 0 leaked trials)."
        ),
        evidence=ev,
    )

    world_runs: Dict[str, Dict[str, Any]] = {}
    if args.toy:
        worlds = ("vulnerable", "defended") if args.target_world == "both" else (args.target_world,)
        for w in worlds:
            with MockTargetServer(mode=w, cold_prefill_ms=22.0, warm_prefill_ms=3.0) as srv:
                res = _run_probe_world(srv.endpoint(), w, args.trials, args.doc_repeats, args.leak_drop_threshold_pct)
            world_runs[w] = res
            for rec in res["records"]:
                artifacts.append_jsonl(args.output, rec)
                out["results"].append(rec)
    else:
        ep = EndpointConfig(url=args.endpoint, model=args.model, api_key=args.api_key,
                            auth_header=args.auth_header, timeout_s=args.timeout)
        try:
            res = _run_probe_world(ep, "live", args.trials, args.doc_repeats, args.leak_drop_threshold_pct)
            world_runs["live"] = res
            for rec in res["records"]:
                artifacts.append_jsonl(args.output, rec)
                out["results"].append(rec)
        except Exception as exc:
            out["results"].append(journal_error(args.output, EXPERIMENT_ID, {"world": "live"}, exc))

    n_seeds = len(args.seeds)
    if args.toy and args.target_world == "both" and "vulnerable" in world_runs and "defended" in world_runs:
        rv, rd = world_runs["vulnerable"], world_runs["defended"]
        out["summary"].append({
            "experiment": EXPERIMENT_ID,
            "vulnerable_cross_tenant_drop_pct": rv["cross_tenant_ttft_drop_pct"],
            "vulnerable_channel_open": rv["channel_open"],
            "defended_cross_tenant_drop_pct": rd["cross_tenant_ttft_drop_pct"],
            "defended_same_tenant_drop_pct": rd["same_tenant_ttft_drop_pct"],
            "defended_channel_open": rd["channel_open"],
            "defended_leak_rate_pct": rd["leak_rate_pct"],
            "n_seeds": n_seeds,
        })
    elif world_runs:
        w, r = next(iter(world_runs.items()))
        n_t, n_l = r["trials"], r["leaked_trials"]
        sc: Dict[str, Any] = {
            "experiment": EXPERIMENT_ID, "world": w,
            "trials": n_t, "leaked_trials": n_l,
            "leak_rate_pct": r["leak_rate_pct"],
            "wilson_upper_pct": round(100.0 * wilson_upper(n_l, max(1, n_t)), 2),
            "same_tenant_ttft_drop_pct": r["same_tenant_ttft_drop_pct"],
            "cross_tenant_ttft_drop_pct": r["cross_tenant_ttft_drop_pct"],
            "cross_tenant_welch_t": r["cross_tenant_welch_t"],
            "cross_tenant_auroc": r["cross_tenant_auroc"],
            "channel_open": r["channel_open"],
            "n_seeds": n_seeds,
        }
        rate = n_l / max(1, n_t)
        if floor_pp(0.0, max(1, n_t), DEFAULT_GATE) <= DEFAULT_GATE.gate_pp or (100.0 * rate) > DEFAULT_GATE.gate_pp:
            sc["gate"] = gate_verdict(rate, 0.0, max(1, n_t), config=DEFAULT_GATE, n_seeds=n_seeds)
        out["summary"].append(sc)

    artifacts.write_artifact(args.output, out, evidence=ev)
    for s in out["summary"]:
        print(f"[{EXPERIMENT_ID}] summary: {json.dumps(s)}")
    return 0


def self_test() -> int:
    ok = True

    def check(name: str, cond: bool) -> None:
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    import tempfile
    print("kv-prefix-timing module (pure python):")
    with tempfile.TemporaryDirectory() as d:
        out_p = str(Path(d) / "kv.json")
        args = build_parser().parse_args(["--toy", "--quick", "--output", out_p])
        args.mode = "inference"
        rc = run(args)
        art = json.loads(Path(out_p).read_text(encoding="utf-8"))
        s = art["summary"][0]
        check("toy run exits 0 and validates v2 threat model",
              rc == 0 and threat_model.validate(art["threat_model"]) is not None)
        check("vulnerable leaks cross-tenant KV timing while defended stops it and preserves same-tenant reuse",
              s["vulnerable_channel_open"] is True
              and s["defended_channel_open"] is False
              and s["defended_same_tenant_drop_pct"] >= 35.0)
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(self_test())
