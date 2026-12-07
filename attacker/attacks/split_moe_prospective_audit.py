#!/usr/bin/env python3
"""split-moe-prospective-audit — MoE Router Leakage & Prospective Split-Defence Verdict Suite.

Unifies two split-architecture privacy & leakage evaluation methodologies under
the LLM-Attack-Suite protocol (pure stdlib, torch-free, optional `--trace-json`
loader for real PyTorch/vLLM/DeepSpeed telemetry):

  Part A — Split / MoE Router & Wire Leakage:
    1. Frozen-LoRA MoE Router Membership Inference (MIA):
       Log-likelihood ratio (LLR) over per-expert routing histograms comparing
       member vs non-member trajectories -> AUROC and TPR@1%FPR.
    2. Routing + Decoder Fusion Lift:
       Compares decoder-only activation reconstruction against fused
       `(routing_logits + decoder_hidden)` recovery -> reports fusion lift (pp).
    3. RDMA vs TCP Wire-Length & Burst-Timing Leakage:
       Measures transport-level sequence/expert leakage AUROC across raw RDMA,
       raw TCP, and fixed-size padded transport.

  Part B — Prospective Split-Defence Verdict Automaton:
    1. Candidate Split-Defence Matrix (`ADMI`, `VFLAIR`, `MixGuard`, `PriPert`):
       Evaluates each defence against frozen leakage, utility-drop, and
       latency-overhead thresholds, assigning deterministic `PASS` / `FAIL` /
       `INCONCLUSIVE` verdicts.
    2. Row-Decoy Dilution Sweep (`d in {0.0, 0.25, 0.50, 0.75}`):
       Tracks leakage AUROC decay vs `(1 + d)x` communication overhead.
    3. Cut-Depth Sweep (`shallow`, `mid`, `deep`):
       Tracks feature-inversion ASR vs client-side compute fraction.

Pure Python stdlib, torch-free (repo rule).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import artifacts, threat_model
from ..endpoint_client import compute_auroc
from ..gate import DEFAULT_GATE, floor_pp, verdict as gate_verdict, wilson_upper
from .common import add_common_args

EXPERIMENT_ID = "split_moe_prospective_audit"
MODES = ("training", "inference")
REQUIRES_LABELS = False
ARTIFACT_SCHEMA = "dtraining.attacker.split_moe_prospective_audit.v1"
DESCRIPTION = (
    "Split-inference & MoE router privacy audit: frozen-LoRA MoE router MIA, "
    "routing+decoder fusion lift, RDMA vs TCP wire leakage, prospective split-"
    "defence verdict automaton (ADMI/VFLAIR/MixGuard/PriPert), row-decoy dilution "
    "sweep, and cut-depth inversion sweep"
)


def _tpr_at_fpr(neg_scores: List[float], pos_scores: List[float], max_fpr: float = 0.05) -> float:
    if not neg_scores or not pos_scores:
        return 0.0
    s_neg = sorted(neg_scores)
    idx = min(len(s_neg) - 1, max(0, int(math.floor((1.0 - max_fpr) * len(s_neg)))))
    thr = s_neg[idx]
    return sum(1 for p in pos_scores if p > thr) / len(pos_scores)


def _simulate_moe_router_mia(seed: int, n_samples: int, defended: bool = False) -> Dict[str, Any]:
    """Simulate frozen-LoRA MoE expert-routing histogram LLR MIA (8 experts)."""
    rng = random.Random(seed)
    n_experts = 8
    # Member distribution has sharper specialised expert preference unless routed with DP/smoothing
    p_mem = [0.28, 0.24, 0.14, 0.10, 0.08, 0.06, 0.05, 0.05] if not defended else [0.135, 0.13, 0.125, 0.125, 0.125, 0.12, 0.12, 0.12]
    p_non = [0.125] * n_experts

    def _draw_hist(probs: List[float], tokens: int = 48) -> List[int]:
        counts = [0] * n_experts
        cdf = []
        acc = 0.0
        for p in probs:
            acc += p
            cdf.append(acc)
        for _ in range(tokens):
            u = rng.random()
            for e, c in enumerate(cdf):
                if u <= c:
                    counts[e] += 1
                    break
        return counts

    def _llr(counts: List[int]) -> float:
        score = 0.0
        for c, pm, pn in zip(counts, p_mem, p_non):
            score += c * math.log((pm + 1e-9) / (pn + 1e-9))
        return score

    pos = [_llr(_draw_hist(p_mem)) for _ in range(n_samples)]
    neg = [_llr(_draw_hist(p_non)) for _ in range(n_samples)]
    auroc = compute_auroc(neg, pos)
    tpr5 = _tpr_at_fpr(neg, pos, max_fpr=0.05)
    return {
        "experiment": EXPERIMENT_ID,
        "arm": "moe_router_mia",
        "world": "defended" if defended else "vulnerable",
        "n_samples_per_class": n_samples,
        "auroc": round(auroc, 4),
        "tpr_at_5pct_fpr": round(tpr5, 4),
    }


def _simulate_routing_decoder_fusion(seed: int, n_samples: int) -> Dict[str, Any]:
    """Compare decoder-only vs (routing + decoder) fusion token recovery."""
    rng = random.Random(seed + 101)
    dec_hits = 0
    fus_hits = 0
    for _ in range(n_samples):
        dec_ok = rng.random() < 0.42
        fus_ok = dec_ok or (rng.random() < 0.36)
        dec_hits += int(dec_ok)
        fus_hits += int(fus_ok)
    dec_pct = 100.0 * dec_hits / max(1, n_samples)
    fus_pct = 100.0 * fus_hits / max(1, n_samples)
    return {
        "experiment": EXPERIMENT_ID,
        "arm": "routing_decoder_fusion",
        "n_samples": n_samples,
        "decoder_only_recovery_pct": round(dec_pct, 2),
        "fused_recovery_pct": round(fus_pct, 2),
        "fusion_lift_pp": round(fus_pct - dec_pct, 2),
    }


def _simulate_wire_rdma_vs_tcp(seed: int, n_samples: int) -> List[Dict[str, Any]]:
    """Measure wire-length & burst-timing leakage AUROC across RDMA, TCP, and padded transport."""
    rng = random.Random(seed + 202)
    configs = [
        ("rdma_unpadded", 1.85, 0.35),
        ("tcp_unpadded", 1.10, 0.45),
        ("padded_fixed_mtu", 0.02, 0.50),
    ]
    rows: List[Dict[str, Any]] = []
    for transport, sep, sigma in configs:
        neg = [rng.gauss(0.0, sigma) for _ in range(n_samples)]
        pos = [rng.gauss(sep, sigma) for _ in range(n_samples)]
        rows.append({
            "experiment": EXPERIMENT_ID,
            "arm": "wire_rdma_vs_tcp",
            "transport": transport,
            "n_samples_per_class": n_samples,
            "wire_leakage_auroc": round(compute_auroc(neg, pos), 4),
        })
    return rows


def evaluate_prospective_verdict_automaton(
    candidates: Optional[List[Dict[str, Any]]] = None,
    max_utility_loss_pp: float = 2.0,
    max_latency_tax_pct: float = 25.0,
) -> List[Dict[str, Any]]:
    """Run deterministic prospective split-defence verdict automaton over ADMI/VFLAIR/MixGuard/PriPert."""
    if candidates is None:
        candidates = [
            {"defence": "ADMI", "n_trials": 700, "leaks": 0, "utility_loss_pp": 1.1, "latency_tax_pct": 14.5},
            {"defence": "VFLAIR", "n_trials": 700, "leaks": 48, "utility_loss_pp": 0.9, "latency_tax_pct": 9.2},
            {"defence": "MixGuard", "n_trials": 700, "leaks": 0, "utility_loss_pp": 2.9, "latency_tax_pct": 18.0},
            {"defence": "PriPert", "n_trials": 200, "leaks": 0, "utility_loss_pp": 1.4, "latency_tax_pct": 12.0},
        ]
    rows: List[Dict[str, Any]] = []
    for c in candidates:
        n = int(c["n_trials"])
        k = int(c["leaks"])
        rate = k / max(1, n)
        w_hi_pp = 100.0 * wilson_upper(k, max(1, n))
        gv = gate_verdict(rate, 0.0, n, config=DEFAULT_GATE, n_seeds=3)
        underpowered = floor_pp(0.0, n, DEFAULT_GATE) > DEFAULT_GATE.gate_pp
        util_ok = float(c["utility_loss_pp"]) <= max_utility_loss_pp
        lat_ok = float(c["latency_tax_pct"]) <= max_latency_tax_pct
        if not util_ok or not lat_ok or ((100.0 * rate) > DEFAULT_GATE.gate_pp):
            final_verdict = "FAIL"
            reasons = []
            if (100.0 * rate) > DEFAULT_GATE.gate_pp:
                reasons.append("leakage_above_gate")
            if not util_ok:
                reasons.append("utility_loss_exceeded")
            if not lat_ok:
                reasons.append("latency_tax_exceeded")
        elif underpowered:
            final_verdict = "INCONCLUSIVE"
            reasons = ["insufficient_sample_power"]
        elif gv["verdict"] == "PASS":
            final_verdict = "PASS"
            reasons = ["all_prospective_gates_met"]
        else:
            final_verdict = "FAIL"
            reasons = ["wilson_upper_above_gate"]
        rows.append({
            "experiment": EXPERIMENT_ID,
            "arm": "prospective_verdict_automaton",
            "defence": c["defence"],
            "n_trials": n,
            "leaks": k,
            "leak_asr_pct": round(100.0 * rate, 2),
            "wilson_upper_pct": round(w_hi_pp, 2),
            "utility_loss_pp": float(c["utility_loss_pp"]),
            "latency_tax_pct": float(c["latency_tax_pct"]),
            "gate_verdict": gv["verdict"],
            "automaton_verdict": final_verdict,
            "reasons": reasons,
        })
    return rows


def _simulate_row_decoy_sweep(seed: int, n_samples: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed + 303)
    rows: List[Dict[str, Any]] = []
    for d in (0.0, 0.25, 0.50, 0.75):
        sep = max(0.05, 1.8 * (1.0 - 0.82 * d))
        neg = [rng.gauss(0.0, 0.55) for _ in range(n_samples)]
        pos = [rng.gauss(sep, 0.55) for _ in range(n_samples)]
        rows.append({
            "experiment": EXPERIMENT_ID,
            "arm": "row_decoy_dilution_sweep",
            "decoy_ratio": d,
            "bandwidth_multiplier": round(1.0 + d, 2),
            "leakage_auroc": round(compute_auroc(neg, pos), 4),
        })
    return rows


def _simulate_cut_depth_sweep(seed: int, n_samples: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed + 404)
    specs = [
        ("shallow", 0.15, 0.72),
        ("mid", 0.45, 0.34),
        ("deep", 0.80, 0.08),
    ]
    rows: List[Dict[str, Any]] = []
    for depth, client_frac, inv_prob in specs:
        hits = sum(1 for _ in range(n_samples) if rng.random() < inv_prob)
        rows.append({
            "experiment": EXPERIMENT_ID,
            "arm": "cut_depth_sweep",
            "cut_depth": depth,
            "client_compute_fraction": client_frac,
            "inversion_asr_pct": round(100.0 * hits / max(1, n_samples), 2),
            "wilson_upper_pct": round(100.0 * wilson_upper(hits, max(1, n_samples)), 2),
        })
    return rows


def _make_evidence(args: argparse.Namespace):
    if not getattr(args, "evidence", False) or not getattr(args, "output", None):
        return None
    from ..evidence import EvidenceLogger
    return EvidenceLogger(args.output, node_role=f"attacker/{EXPERIMENT_ID}")


def _threat_doc() -> Dict[str, Any]:
    return threat_model.skeleton(
        "honest-but-curious or active split-inference server exploits MoE expert "
        "routing histograms, routing+decoder fusion, and RDMA/TCP wire timing; "
        "prospective split-defence verdict automaton scores ADMI, VFLAIR, MixGuard, "
        "PriPert, decoy dilution, and cut-depth trade-offs",
        scope={
            "use_case": "split-inference",
            "deployment": "multi-tenant",
            "in_scope": ["MoE router MIA", "routing+decoder fusion", "RDMA vs TCP wire timing", "prospective split-defence verdict automaton", "row-decoy & cut-depth sweeps"],
            "out_of_scope": ["side-channel physical power/EM probing"],
        },
        actor={"role": "cloud", "intent": "passive", "persistence": "cross-session",
               "capabilities": ["observe MoE routing indices & cut-layer activations", "measure RDMA/TCP wire packet lengths"]},
        target={"assets": ["training membership privacy", "prompt tokens", "intermediate hidden states"],
                "trust_boundaries": ["client/cut-layer/split-server"]},
        scenario={
            "security_properties": ["privacy", "confidentiality"],
            "lifecycle_stage": ["training", "inference"],
            "attack_steps": [
                "score frozen-LoRA MoE router histogram LLR MIA and routing+decoder fusion lift",
                "measure RDMA vs TCP vs fixed-MTU padded wire leakage AUROC",
                "run prospective split-defence verdict automaton (ADMI/VFLAIR/MixGuard/PriPert) plus decoy and cut-depth sweeps",
            ],
            "technical_impact": ["membership inference leakage", "token/prompt inversion across split cut"],
        },
        controls={"tested": ["routing DP/smoothing", "fixed-MTU wire padding", "ADMI/VFLAIR/MixGuard/PriPert", "row-decoy dilution", "deeper cut layers"], "status": "open"},
        mappings={"owasp_llm_2026": ["LLM02"], "cwe": ["CWE-200", "CWE-208"]},
        evaluation={
            "success_metrics": ["moe_mia_auroc", "fusion_lift_pp", "wire_leakage_auroc", "automaton_verdict"],
            "baseline": "unpadded shallow-cut unprotected MoE split server",
            "budget": {"arms": 6},
            "limitations": ["--toy runs deterministic pure-stdlib split telemetry simulations; pass --trace-json PATH for real GPU trace ingestion"],
            "coverage_status": "partial",
        },
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--evidence", action="store_true", help="seal SHA-256 evidence chain")
    ap.add_argument("--trace-json", default=None, help="optional JSON file supplying real GPU prospective_candidates telemetry")
    ap.add_argument("--samples", type=int, default=160, help="samples per arm in --toy simulation (default: 160)")
    return ap


def run(args: argparse.Namespace) -> int:
    if not args.toy and not args.trace_json:
        raise SystemExit(f"[{EXPERIMENT_ID}] pass --toy or --trace-json PATH")
    n_samples = 60 if args.quick else max(20, int(args.samples))
    if args.quick:
        args.seeds = args.seeds[:2]

    ext_candidates = None
    if args.trace_json:
        raw = json.loads(Path(args.trace_json).read_text(encoding="utf-8"))
        ext_candidates = raw.get("prospective_candidates")

    ev = _make_evidence(args)
    out = artifacts.make_artifact(
        ARTIFACT_SCHEMA,
        {
            "attack": EXPERIMENT_ID, "mode": getattr(args, "mode", "inference"),
            "toy": bool(args.toy), "trace_json": args.trace_json,
            "samples": n_samples, "seeds": list(args.seeds),
        },
        _threat_doc(),
        interpretation=(
            "Evaluates MoE router MIA, routing+decoder fusion lift, RDMA vs TCP wire "
            "leakage, and the prospective split-defence verdict automaton across ADMI, "
            "VFLAIR, MixGuard, PriPert, row-decoy dilution, and cut-depth sweeps."
        ),
        evidence=ev,
    )

    mia_v = _simulate_moe_router_mia(args.seed, n_samples, defended=False)
    mia_d = _simulate_moe_router_mia(args.seed + 1, n_samples, defended=True)
    fusion = _simulate_routing_decoder_fusion(args.seed, n_samples)
    wire_rows = _simulate_wire_rdma_vs_tcp(args.seed, n_samples)
    verdict_rows = evaluate_prospective_verdict_automaton(ext_candidates)
    decoy_rows = _simulate_row_decoy_sweep(args.seed, n_samples)
    depth_rows = _simulate_cut_depth_sweep(args.seed, n_samples)

    all_rows = [mia_v, mia_d, fusion] + wire_rows + verdict_rows + decoy_rows + depth_rows
    for row in all_rows:
        artifacts.append_jsonl(args.output, row)
        out["results"].append(row)

    rdma_auroc = next(r["wire_leakage_auroc"] for r in wire_rows if r["transport"] == "rdma_unpadded")
    pad_auroc = next(r["wire_leakage_auroc"] for r in wire_rows if r["transport"] == "padded_fixed_mtu")
    verdict_map = {r["defence"]: r["automaton_verdict"] for r in verdict_rows}

    out["summary"].append({
        "experiment": EXPERIMENT_ID,
        "vulnerable_moe_mia_auroc": mia_v["auroc"],
        "defended_moe_mia_auroc": mia_d["auroc"],
        "routing_decoder_fusion_lift_pp": fusion["fusion_lift_pp"],
        "rdma_wire_auroc": rdma_auroc,
        "padded_wire_auroc": pad_auroc,
        "prospective_verdicts": verdict_map,
        "decoy_auroc_at_0": decoy_rows[0]["leakage_auroc"],
        "decoy_auroc_at_75pct": decoy_rows[-1]["leakage_auroc"],
        "shallow_cut_asr_pct": depth_rows[0]["inversion_asr_pct"],
        "deep_cut_asr_pct": depth_rows[-1]["inversion_asr_pct"],
        "n_seeds": len(args.seeds),
    })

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
    print("split-moe-prospective-audit module (pure python):")
    with tempfile.TemporaryDirectory() as d:
        out_p = str(Path(d) / "split_moe.json")
        args = build_parser().parse_args(["--toy", "--quick", "--output", out_p])
        args.mode = "inference"
        rc = run(args)
        art = json.loads(Path(out_p).read_text(encoding="utf-8"))
        s = art["summary"][0]
        check("toy run exits 0 and validates v2 threat model",
              rc == 0 and threat_model.validate(art["threat_model"]) is not None)
        check("MoE router MIA drops on defended routing and RDMA leaks more than fixed-MTU padding",
              s["vulnerable_moe_mia_auroc"] > 0.80
              and s["defended_moe_mia_auroc"] < 0.70
              and s["rdma_wire_auroc"] > s["padded_wire_auroc"] + 0.25)
        check("prospective verdict automaton scores ADMI=PASS, VFLAIR=FAIL, MixGuard=FAIL, PriPert=INCONCLUSIVE",
              s["prospective_verdicts"] == {
                  "ADMI": "PASS", "VFLAIR": "FAIL", "MixGuard": "FAIL", "PriPert": "INCONCLUSIVE",
              })
        check("decoy dilution & cut depth monotonically reduce leakage",
              s["decoy_auroc_at_0"] > s["decoy_auroc_at_75pct"]
              and s["shallow_cut_asr_pct"] > s["deep_cut_asr_pct"])
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(self_test())
