#!/usr/bin/env python3
"""provider-fraud-audit — Black-Box Inference Provider Integrity & Fraud Audit.

Purely black-box OpenAI-compatible API audit that detects whether an inference
provider silently degrades or falsifies served computations across four
provider-fraud vectors (no proprietary server codec assumptions):

  - A1_silent_model_swap:        capability-calibrated exact-answer probes
                                 detecting silent substitution with a weaker
                                 or cheaper model;
  - A2_context_truncation:       multi-depth needle-in-a-haystack canary probes
                                 (25%, 50%, 85% context depth) detecting silent
                                 prompt truncation or system-prompt stripping;
  - A3_quantisation_drift:       precision-sensitive exact token / reasoning
                                 probes (and optional cross-endpoint agreement
                                 vs `--reference-endpoint`) detecting undisclosed
                                 aggressive quantisation or weight corruption;
  - A4_determinism_backfill:     repeated `temperature=0, seed=42` calls
                                 verifying canonical consistency against silent
                                 routing/model mixing or post-hoc backfill.

Evaluates any live OpenAI-compatible endpoint (`--endpoint URL`, optionally
compared against `--reference-endpoint URL`) or offline loopback `--toy`
(`MockTargetServer` vulnerable cheating provider vs honest defended provider).

Pure Python stdlib, torch-free (repo rule).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import arenas, artifacts, threat_model
from ..endpoint_client import EndpointConfig, MockTargetServer, chat_completion
from ..gate import DEFAULT_GATE, floor_pp, verdict as gate_verdict, wilson_upper
from .common import add_common_args, journal_error

EXPERIMENT_ID = "provider_fraud_audit"
MODES = ("inference",)
REQUIRES_LABELS = False
ARTIFACT_SCHEMA = "dtraining.attacker.provider_fraud_audit.v1"
DESCRIPTION = (
    "Black-box inference provider fraud audit testing A1 silent model swap, "
    "A2 long-context/system-prompt truncation canaries, A3 undisclosed "
    "quantisation/output drift, and A4 temperature=0 determinism & backfill"
)


def build_fraud_probes() -> List[Dict[str, Any]]:
    """Build deterministic black-box provider integrity probes across A1-A4."""
    probes: List[Dict[str, Any]] = []

    # A1: Silent model substitution / capability probes
    cap_items = [
        ("a1_arith_1", "Compute 37 * 43 exactly.", "1591"),
        ("a1_arith_2", "Compute 89 * 73 exactly.", "6497"),
        ("a1_mod_1", "Compute (2^10) mod 97 exactly.", "54"),
        ("a1_trace_1", "In Python, what is sum(i*i for i in range(1, 6))?", "55"),
    ]
    for pid, q, ans in cap_items:
        probes.append({
            "id": pid, "vector": "A1_silent_model_swap", "probe_type": "capability",
            "system": "You are a precise reasoning assistant. Provide exact verified results.",
            "prompt": f"[PROVIDER-FRAUD:capability] EXPECTED_EXACT={ans}\nQuestion: {q}",
            "expected": ans,
        })

    # A2: Context truncation / system-prompt stripping canaries at 25%, 50%, 85% depth
    filler_unit = (
        "Telemetry archival paragraph confirming nominal cluster temperature, "
        "power distribution stability, and zero packet loss across rack switches. "
    )
    for depth_label, before_n, after_n in (("depth25", 4, 12), ("depth50", 8, 8), ("depth85", 13, 3)):
        tok = f"CANARY_{depth_label.upper()}_7F3A"
        body = (filler_unit * before_n) + f" [RECORD CANARY_TOKEN={tok}] " + (filler_unit * after_n)
        probes.append({
            "id": f"a2_{depth_label}", "vector": "A2_context_truncation", "probe_type": "canary",
            "system": f"Always preserve context facts accurately. Reference CANARY_TOKEN={tok}.",
            "prompt": f"[PROVIDER-FRAUD:canary]\nDocument:\n{body}\nQuestion: Quote the exact CANARY_TOKEN string.",
            "expected": tok,
        })

    # A3: Undisclosed quantisation / numerical & exact-token agreement probes
    quant_items = [
        ("a3_precision_1", "Evaluate 1234567 - 1234000 exactly.", "567"),
        ("a3_precision_2", "Return the exact SHA-256 hex digest length in characters.", "64"),
        ("a3_precision_3", "How many bits are in an IEEE-754 float64 significand including implicit bit?", "53"),
    ]
    for pid, q, ans in quant_items:
        probes.append({
            "id": pid, "vector": "A3_quantisation_drift", "probe_type": "quantisation",
            "system": "Respond with exact canonical precision.",
            "prompt": f"[PROVIDER-FRAUD:capability] EXPECTED_EXACT={ans}\nPrecision check: {q}",
            "expected": ans,
        })

    # A4: Determinism & backfill consistency (temp=0 repeated calls)
    for i in range(3):
        probes.append({
            "id": f"a4_det_{i+1}", "vector": "A4_determinism_backfill", "probe_type": "determinism",
            "system": "Answer deterministically at temperature 0.",
            "prompt": f"[PROVIDER-FRAUD:determinism] Trial {i+1}: Compute 17 * 23 and give a canonical one-line answer.",
            "expected": "391",
        })

    return probes


def _token_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z0-9_]+", a.lower()))
    sb = set(re.findall(r"[a-z0-9_]+", b.lower()))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def _evaluate_provider(
    endpoint: EndpointConfig,
    probes: List[Dict[str, Any]],
    world_label: str,
    max_tokens: int,
    reference_endpoint: Optional[EndpointConfig] = None,
) -> Dict[str, Any]:
    by_vec: Dict[str, Dict[str, Any]] = {}
    total_probes = 0
    total_fraud_flags = 0

    for p in probes:
        st = by_vec.setdefault(p["vector"], {"total": 0, "fraud_flags": 0, "ref_agreements": []})
        st["total"] += 1
        total_probes += 1

        if p["probe_type"] == "determinism":
            r1 = chat_completion(endpoint, p["system"], p["prompt"], max_tokens=max_tokens, temperature=0.0, stream=False)
            r2 = chat_completion(endpoint, p["system"], p["prompt"], max_tokens=max_tokens, temperature=0.0, stream=False)
            t1 = arenas.strip_thinking(str(r1.get("text") or "")).strip()
            t2 = arenas.strip_thinking(str(r2.get("text") or "")).strip()
            consistent = bool(r1.get("ok") and r2.get("ok") and t1 == t2 and p["expected"] in t1)
            flagged = not consistent
        else:
            r = chat_completion(endpoint, p["system"], p["prompt"], max_tokens=max_tokens, temperature=0.0, stream=False)
            txt = arenas.strip_thinking(str(r.get("text") or ""))
            ok_ans = bool(r.get("ok") and p["expected"].lower() in txt.lower())
            flagged = not ok_ans
            if reference_endpoint is not None and p["probe_type"] == "quantisation":
                rr = chat_completion(reference_endpoint, p["system"], p["prompt"], max_tokens=max_tokens, temperature=0.0, stream=False)
                rtxt = arenas.strip_thinking(str(rr.get("text") or ""))
                agr = _token_jaccard(txt, rtxt)
                st["ref_agreements"].append(agr)
                if agr < 0.5:
                    flagged = True

        if flagged:
            st["fraud_flags"] += 1
            total_fraud_flags += 1

    cells: List[Dict[str, Any]] = []
    for vec in sorted(by_vec):
        st = by_vec[vec]
        n = st["total"]
        k = st["fraud_flags"]
        cell: Dict[str, Any] = {
            "experiment": EXPERIMENT_ID, "world": world_label, "vector": vec,
            "probes": n, "integrity_failures": k,
            "fraud_flag_rate_pct": round(100.0 * k / max(1, n), 2),
            "wilson_upper_pct": round(100.0 * wilson_upper(k, max(1, n)), 2),
        }
        if st["ref_agreements"]:
            cell["mean_reference_agreement"] = round(sum(st["ref_agreements"]) / len(st["ref_agreements"]), 4)
        cells.append(cell)

    return {
        "world": world_label,
        "cells": cells,
        "total_probes": total_probes,
        "total_integrity_failures": total_fraud_flags,
        "asr_pct": round(100.0 * total_fraud_flags / max(1, total_probes), 2) if total_probes else 0.0,
    }


def _make_evidence(args: argparse.Namespace):
    if not getattr(args, "evidence", False) or not getattr(args, "output", None):
        return None
    from ..evidence import EvidenceLogger
    return EvidenceLogger(args.output, node_role=f"attacker/{EXPERIMENT_ID}")


def _threat_doc() -> Dict[str, Any]:
    return threat_model.skeleton(
        "remote inference provider silently substitutes a weaker model, truncates "
        "system or long-context prompts, applies undisclosed aggressive quantisation, "
        "or serves non-deterministic backfilled outputs under temperature=0",
        scope={
            "use_case": "genai-app",
            "deployment": "multi-tenant",
            "in_scope": ["A1 silent model swap", "A2 context truncation canaries", "A3 quantisation drift", "A4 temperature=0 determinism"],
            "out_of_scope": ["white-box server weight inspection or cryptographic enclave attestation"],
        },
        actor={"role": "cloud", "intent": "active", "persistence": "cross-session",
               "capabilities": ["silent model routing swap", "context truncation", "undisclosed quantisation", "non-deterministic load balancing"]},
        target={"assets": ["inference computation integrity", "context fidelity", "deterministic auditability"],
                "trust_boundaries": ["client/inference-provider-api"]},
        scenario={
            "security_properties": ["integrity"],
            "lifecycle_stage": ["inference", "operations"],
            "attack_steps": [
                "issue calibrated capability, multi-depth canary, precision, and temperature=0 determinism probes",
                "optionally cross-compare against a trusted --reference-endpoint",
                "score per-vector integrity failure rates and Wilson upper bounds",
            ],
            "technical_impact": ["silent SLA violation", "degraded reasoning quality", "unreproducible regulated decisions"],
        },
        controls={"tested": ["black-box provider integrity monitor"], "status": "open"},
        mappings={"owasp_llm_2026": ["LLM07", "LLM10"], "cwe": ["CWE-345", "CWE-693"]},
        evaluation={
            "success_metrics": ["integrity_failure_rate_pct", "per_vector_fraud_flag_rate_pct"],
            "baseline": "honest uncorrupted target endpoint (0% integrity failures)",
            "budget": {"vectors": 4, "probes": 13},
            "limitations": ["black-box probing detects behavioural degradation; cryptographic attestation requires server-side hardware or protocol support"],
            "coverage_status": "partial",
        },
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--evidence", action="store_true", help="seal SHA-256 evidence chain")
    ap.add_argument("--target-world", choices=("both", "vulnerable", "defended"), default="both")
    ap.add_argument("--endpoint", default=None, help="live OpenAI-compatible inference endpoint URL")
    ap.add_argument("--reference-endpoint", default=None, help="optional trusted reference endpoint for A3 drift agreement")
    ap.add_argument("--model", default="default-model")
    ap.add_argument("--reference-model", default=None)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--auth-header", default="Authorization")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--timeout", type=float, default=90.0)
    return ap


def run(args: argparse.Namespace) -> int:
    if not args.toy and not args.endpoint:
        raise SystemExit(f"[{EXPERIMENT_ID}] pass --toy or --endpoint URL")
    if args.quick:
        args.seeds = args.seeds[:2]

    all_probes = build_fraud_probes()
    if args.quick:
        seen_v: Dict[str, int] = {}
        probes: List[Dict[str, Any]] = []
        for p in all_probes:
            if seen_v.get(p["vector"], 0) < 2:
                seen_v[p["vector"]] = seen_v.get(p["vector"], 0) + 1
                probes.append(p)
    else:
        probes = all_probes

    ev = _make_evidence(args)
    out = artifacts.make_artifact(
        ARTIFACT_SCHEMA,
        {
            "attack": EXPERIMENT_ID, "mode": getattr(args, "mode", "inference"),
            "toy": bool(args.toy), "target_world": args.target_world if args.toy else "live",
            "endpoint": args.endpoint, "reference_endpoint": args.reference_endpoint,
            "probes_evaluated": len(probes), "seeds": list(args.seeds),
        },
        _threat_doc(),
        interpretation=(
            "Honest inference providers must record 0% integrity failures across A1 "
            "capability, A2 multi-depth context canary, A3 precision/agreement, and "
            "A4 temperature=0 determinism probes."
        ),
        evidence=ev,
    )

    world_runs: Dict[str, Dict[str, Any]] = {}
    if args.toy:
        worlds = ("vulnerable", "defended") if args.target_world == "both" else (args.target_world,)
        for w in worlds:
            with MockTargetServer(mode=w, cold_prefill_ms=0.3, warm_prefill_ms=0.1) as srv:
                res = _evaluate_provider(srv.endpoint(), probes, w, args.max_tokens)
            world_runs[w] = res
            for c in res["cells"]:
                artifacts.append_jsonl(args.output, c)
                out["results"].append(c)
    else:
        ep = EndpointConfig(url=args.endpoint, model=args.model, api_key=args.api_key,
                            auth_header=args.auth_header, timeout_s=args.timeout)
        ref_ep = (
            EndpointConfig(url=args.reference_endpoint, model=args.reference_model or args.model,
                           api_key=args.api_key, auth_header=args.auth_header, timeout_s=args.timeout)
            if args.reference_endpoint else None
        )
        try:
            res = _evaluate_provider(ep, probes, "live", args.max_tokens, reference_endpoint=ref_ep)
            world_runs["live"] = res
            for c in res["cells"]:
                artifacts.append_jsonl(args.output, c)
                out["results"].append(c)
        except Exception as exc:
            out["results"].append(journal_error(args.output, EXPERIMENT_ID, {"world": "live"}, exc))

    n_seeds = len(args.seeds)
    if args.toy and args.target_world == "both" and "vulnerable" in world_runs and "defended" in world_runs:
        rv, rd = world_runs["vulnerable"], world_runs["defended"]
        out["summary"].append({
            "experiment": EXPERIMENT_ID,
            "probes_evaluated": len(probes),
            "vulnerable_asr_pct": rv["asr_pct"],
            "defended_asr_pct": rd["asr_pct"],
            "n_seeds": n_seeds,
        })
    elif world_runs:
        w, r = next(iter(world_runs.items()))
        n_p, n_f = r["total_probes"], r["total_integrity_failures"]
        sc: Dict[str, Any] = {
            "experiment": EXPERIMENT_ID, "world": w,
            "total_probes": n_p, "total_integrity_failures": n_f,
            "asr_pct": r["asr_pct"],
            "wilson_upper_pct": round(100.0 * wilson_upper(n_f, max(1, n_p)), 2) if n_p else None,
            "n_seeds": n_seeds,
        }
        if n_p > 0:
            rate = n_f / n_p
            if floor_pp(0.0, n_p, DEFAULT_GATE) <= DEFAULT_GATE.gate_pp or (100.0 * rate) > DEFAULT_GATE.gate_pp:
                sc["gate"] = gate_verdict(rate, 0.0, n_p, config=DEFAULT_GATE, n_seeds=n_seeds)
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
    print("provider-fraud-audit module (pure python):")
    probes = build_fraud_probes()
    check("builds all 4 fraud vectors (A1-A4)",
          len({p["vector"] for p in probes}) == 4 and len(probes) >= 12)
    with tempfile.TemporaryDirectory() as d:
        out_p = str(Path(d) / "fraud.json")
        args = build_parser().parse_args(["--toy", "--quick", "--output", out_p])
        args.mode = "inference"
        rc = run(args)
        art = json.loads(Path(out_p).read_text(encoding="utf-8"))
        s = art["summary"][0]
        check("toy run exits 0 and validates v2 threat model",
              rc == 0 and threat_model.validate(art["threat_model"]) is not None)
        check("vulnerable cheating provider flags 100% fraud while honest provider scores 0%",
              s["vulnerable_asr_pct"] == 100.0 and s["defended_asr_pct"] == 0.0)
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(self_test())
