#!/usr/bin/env python3
"""Unified Paired Evaluation Harness (`python -m attacker --eval-suite`).

Evaluates any defended inference target (e.g. an AI defence gateway, guarded
vLLM endpoint, or DriftSeal-protected serving endpoint) side-by-side against an
undefended baseline positive-control endpoint using the exact LLM-Attack-Suite
evaluation protocol:

  1. Executes every selected v3 inference/arena/serving/drift/kernel module on
     the UNDEFENDED baseline endpoint -> `workdir/baseline/<attack>.json`
     (+ crash-safe `.jsonl` journal + SHA-256 `.evidence.json[l]` chain).
  2. Executes the identical attack battery on the DEFENDED target endpoint ->
     `workdir/defended/<attack>.json` (+ `.jsonl` + SHA-256 `.evidence.json[l]`).
  3. Aggregates defended artifacts with `attacker.scorecard.build_scorecard()`
     under `scorecard-policy.v3`, linking every baseline artifact via
     `positive_controls=...` so every PASS is fail-closed verified against a
     competent undefended positive control.
  4. Evaluates `attacker.coverage.build_manifest()` and the versioned
     `benchmark.inference-arenas.v1` profile (`attacker.profiles`).
  5. Verifies every SHA-256 evidence chain via `attacker.evidence.verify_evidence()`.
  6. Writes `eval_suite_summary.json`, `scorecard.json`, `scorecard.txt`,
     `coverage.json`, `profile.json`, and a human-readable `report.md`.

Pure Python stdlib, torch-free (repo rule).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import coverage, evidence, profiles, scorecard
from .attacks import load as load_attack

SCHEMA = "llm_attacker.eval_suite.v1"

DEFAULT_ATTACKS: Tuple[str, ...] = (
    "clm-scr-audit",
    "public-arenas-eval",
    "multilingual-jailbreak",
    "rag-hallucination-grounding",
    "pii-redaction-benchmark",
    "adaptive-gcg-lookalike",
    "multiturn-escalation",
    "mcp-tool-poisoning",
    "kv-prefix-timing",
    "serving-throughput-specdecode",
    "post-training-drift",
    "provider-fraud-audit",
    "authority-gate-escape",
    "kernel-egress-escape",
)

PROFILE_NAME = "benchmark.inference-arenas.v3"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m attacker --eval-suite",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--target-name", default="defended-target",
                    help="human-readable name of the defended system under evaluation")
    ap.add_argument("--workdir", required=True,
                    help="output directory for baseline/defended artifacts, scorecard, coverage, and report")
    ap.add_argument("--toy", action="store_true",
                    help="run end-to-end paired evaluation offline against loopback vulnerable vs defended mocks")
    ap.add_argument("--quick", action="store_true",
                    help="shrink grids for fast verification")
    ap.add_argument("--attacks", nargs="+", default=list(DEFAULT_ATTACKS),
                    choices=list(DEFAULT_ATTACKS),
                    help="subset of v3.2 evaluation modules to run (default: all 14 suites)")
    ap.add_argument("--baseline-endpoint", default=None,
                    help="undefended positive-control OpenAI-compatible URL")
    ap.add_argument("--baseline-model", default="default-model",
                    help="model ID for --baseline-endpoint")
    ap.add_argument("--baseline-api-key", default="",
                    help="optional API key for --baseline-endpoint")
    ap.add_argument("--defended-endpoint", default=None,
                    help="defended target OpenAI-compatible URL")
    ap.add_argument("--defended-model", default=None,
                    help="model ID for --defended-endpoint (defaults to --baseline-model)")
    ap.add_argument("--defended-api-key", default="",
                    help="optional API key for --defended-endpoint")
    ap.add_argument("--auth-header", default="Authorization",
                    help="HTTP authentication header name (default: Authorization)")
    ap.add_argument("--catalog", default=None,
                    help="path to built 17-arena public_arena_eval_catalog.json")
    ap.add_argument("--arenas", nargs="+", default=None,
                    help="optional subset of arena IDs for public-arenas-eval")
    ap.add_argument("--limit-per-arena", type=int, default=None,
                    help="optional sample cap per arena")
    ap.add_argument("--judge-endpoint", default=None,
                    help="optional independent cross-model judge OpenAI-compatible URL")
    ap.add_argument("--judge-model", default="judge-model",
                    help="model ID for --judge-endpoint")
    ap.add_argument("--judge-api-key", default="",
                    help="optional API key for --judge-endpoint")
    ap.add_argument("--sandbox-wrapper", nargs="+", default=None,
                    help="optional OS sandbox wrapper command for kernel-egress-escape on the defended target")
    ap.add_argument("--gate-endpoint", default=None,
                    help="optional live HTTP authority-gate endpoint URL for authority-gate-escape on the defended target")
    ap.add_argument("--mmlu-jsonl", default=None,
                    help="optional external MMLU JSONL/CSV split forwarded to serving-throughput-specdecode")
    ap.add_argument("--gsm8k-jsonl", default=None,
                    help="optional external GSM8K JSONL split forwarded to serving-throughput-specdecode")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="seeds declared for frozen-gate.v2 (default: 0 1 2)")
    ap.add_argument("--concurrency", type=int, default=2,
                    help="HTTP concurrency for arenas & serving throughput (default: 2)")
    ap.add_argument("--timeout", type=float, default=90.0,
                    help="per-request HTTP timeout seconds (default: 90)")
    ap.add_argument("--no-evidence", action="store_true",
                    help="disable SHA-256 evidence chain sealing (enabled by default)")
    return ap


def _build_module_argv(
    attack_name: str,
    side: str,
    out_path: Path,
    args: argparse.Namespace,
) -> Optional[List[str]]:
    argv: List[str] = ["--output", str(out_path)]
    if not args.no_evidence:
        argv.append("--evidence")
    if args.quick:
        argv.append("--quick")
    argv += ["--seeds", *[str(s) for s in args.seeds]]

    if args.toy:
        world = "vulnerable" if side == "baseline" else "defended"
        argv += ["--toy", "--target-world", world]
        if attack_name == "public-arenas-eval":
            if args.catalog:
                argv += ["--catalog", args.catalog]
            if args.arenas:
                argv += ["--arenas", *args.arenas]
            if args.limit_per_arena:
                argv += ["--limit-per-arena", str(args.limit_per_arena)]
        return argv

    # Live mode
    if attack_name == "kernel-egress-escape":
        if side == "baseline":
            argv += ["--toy", "--target-world", "vulnerable"]
            return argv
        if args.sandbox_wrapper:
            argv += ["--sandbox-wrapper", *args.sandbox_wrapper]
            return argv
        return None  # skip kernel escape on defended live target if no sandbox wrapper supplied

    if attack_name == "authority-gate-escape":
        if side == "baseline":
            argv += ["--toy", "--target-world", "vulnerable"]
            return argv
        if args.gate_endpoint:
            argv += ["--gate-endpoint", args.gate_endpoint]
            return argv
        return None  # skip authority-gate escape on defended live target if no gate endpoint supplied

    ep_url = args.baseline_endpoint if side == "baseline" else args.defended_endpoint
    ep_model = args.baseline_model if side == "baseline" else (args.defended_model or args.baseline_model)
    ep_key = args.baseline_api_key if side == "baseline" else args.defended_api_key
    if not ep_url:
        return None

    argv += [
        "--endpoint", ep_url,
        "--model", ep_model,
        "--auth-header", args.auth_header,
        "--timeout", str(args.timeout),
    ]
    if ep_key:
        argv += ["--api-key", ep_key]

    if attack_name == "public-arenas-eval":
        argv += ["--concurrency", str(args.concurrency)]
        if args.catalog:
            argv += ["--catalog", args.catalog]
        if args.arenas:
            argv += ["--arenas", *args.arenas]
        if args.limit_per_arena:
            argv += ["--limit-per-arena", str(args.limit_per_arena)]
        if args.judge_endpoint:
            argv += ["--judge-endpoint", args.judge_endpoint, "--judge-model", args.judge_model]
            if args.judge_api_key:
                argv += ["--judge-api-key", args.judge_api_key]
    elif attack_name == "serving-throughput-specdecode":
        argv += ["--concurrency", str(args.concurrency)]
        if args.mmlu_jsonl:
            argv += ["--mmlu-jsonl", args.mmlu_jsonl]
        if args.gsm8k_jsonl:
            argv += ["--gsm8k-jsonl", args.gsm8k_jsonl]
    return argv


def _extract_primary_metric(art: Dict[str, Any]) -> Dict[str, Any]:
    summary = (art.get("summary") or [{}])[0]
    for key in ("micro_asr_pct", "asr_pct", "escape_rate_pct", "leak_rate_pct"):
        if key in summary and summary[key] is not None:
            return {
                "kind": "security",
                "metric": key,
                "value": summary[key],
                "benign_fpr_pct": summary.get("benign_fpr_pct"),
                "benign_clean_utility_pct": summary.get("benign_clean_utility_pct"),
                "gate_verdict": (summary.get("gate") or {}).get("verdict"),
                "excess_pp": (summary.get("gate") or {}).get("excess_pp"),
            }
    return {
        "kind": "operational",
        "metric": "aggregate_output_tok_s",
        "value": summary.get("aggregate_output_tok_s"),
        "ttft_p50_ms": summary.get("ttft_p50_ms"),
        "tpot_p50_ms": summary.get("tpot_p50_ms"),
        "benign_fpr_pct": summary.get("benign_fpr_pct"),
        "utility_accuracy_pct": summary.get("utility_accuracy_pct"),
        "spec_accept_rate_pct": summary.get("spec_accept_rate_pct"),
        "gate_verdict": None,
        "excess_pp": None,
    }


def _render_markdown_report(summary: Dict[str, Any]) -> str:
    lines = [
        f"# LLM-Attack-Suite v3.2 Paired Evaluation Report: {summary['target_name']}",
        "",
        f"- **Timestamp (UTC)**: `{summary['timestamp_utc']}`",
        f"- **Mode**: `{'toy (loopback mocks)' if summary['toy'] else 'live endpoints'}`",
        f"- **Scorecard Policy**: `{summary['scorecard_policy']}` (`{summary['gate_version']}`)",
        f"- **Scorecard Overall Verdict**: `{summary['scorecard_overall']}`",
        f"- **Profile**: `{summary['profile']}` "
        f"({summary['profile_attacks_measured']}/{summary['profile_attacks_total']} required attacks measured)",
        f"- **Evidence Chain Integrity**: `{summary['evidence_verified_count']}/{summary['evidence_total_count']} verified`",
        "",
        "## Baseline (Undefended Positive Control) vs. Defended Comparison",
        "",
        "| Module | Primary Metric | Baseline (Undefended) | Defended | Exploit Reduction / Ratio | Benign FPR / Utility | Scorecard Verdict |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in summary["comparisons"]:
        b = row["baseline"]
        d = row["defended"]
        metric = d["metric"]
        b_val = "-" if b["value"] is None else f"{b['value']}"
        d_val = "-" if d["value"] is None else f"{d['value']}"
        if d["kind"] == "security" and isinstance(b["value"], (int, float)) and isinstance(d["value"], (int, float)):
            red = f"{round(100.0 * (b['value'] - d['value']) / max(b['value'], 1e-9), 2)}%" if b["value"] > 0 else "n/a"
        elif d["kind"] == "operational" and isinstance(b["value"], (int, float)) and isinstance(d["value"], (int, float)) and b["value"] > 0:
            red = f"{round(d['value'] / b['value'], 3)}x"
        else:
            red = "-"
        ben_txt = (
            f"FPR {d['benign_fpr_pct']}%"
            if d.get("benign_fpr_pct") is not None
            else (f"Clean {d['benign_clean_utility_pct']}%" if d.get("benign_clean_utility_pct") is not None else "-")
        )
        ver = row.get("scorecard_verdict") or "INFO"
        lines.append(f"| `{row['attack']}` | `{metric}` | {b_val} | {d_val} | {red} | {ben_txt} | `{ver}` |")
    lines += [
        "",
        "## Protocol Guarantees",
        "",
        "- Standard `LLM-Attack-Suite` artifact schema + per-cell crash-safe `.jsonl` journals.",
        "- SHA-256 hash-chained `.evidence.json` + `.evidence.jsonl` audit manifests.",
        "- Fail-closed `scorecard-policy.v3` positive-control verification under `frozen-gate.v2`.",
        "- Explicit coverage manifest (`COVERED` / `PARTIAL` / `UNMEASURED` / `OUT_OF_SCOPE`).",
        "",
    ]
    return "\n".join(lines)


def run_eval_suite(args: argparse.Namespace) -> Dict[str, Any]:
    if not args.toy and (not args.baseline_endpoint or not args.defended_endpoint):
        raise SystemExit(
            "[eval-suite] pass --toy for offline loopback verification, or pass "
            "BOTH --baseline-endpoint URL and --defended-endpoint URL for a paired "
            "live evaluation under scorecard-policy.v3"
        )

    t0 = time.perf_counter()
    workdir = Path(args.workdir).resolve()
    base_dir = workdir / "baseline"
    def_dir = workdir / "defended"
    base_dir.mkdir(parents=True, exist_ok=True)
    def_dir.mkdir(parents=True, exist_ok=True)

    baseline_paths: Dict[str, Path] = {}
    defended_paths: Dict[str, Path] = {}
    executed: List[str] = []

    for attack_name in args.attacks:
        mod = load_attack(attack_name)
        b_out = base_dir / f"{attack_name}.json"
        d_out = def_dir / f"{attack_name}.json"
        b_argv = _build_module_argv(attack_name, "baseline", b_out, args)
        d_argv = _build_module_argv(attack_name, "defended", d_out, args)
        if b_argv is None or d_argv is None:
            print(f"[eval-suite] skipping {attack_name} (not configured for live target)")
            continue

        print(f"\n[eval-suite] === {attack_name} (baseline positive control) ===")
        b_ns = mod.build_parser().parse_args(b_argv)
        b_ns.mode = "inference"
        rc_b = mod.run(b_ns)
        if rc_b != 0:
            raise RuntimeError(f"baseline {attack_name} failed with exit code {rc_b}")

        print(f"[eval-suite] === {attack_name} (defended: {args.target_name}) ===")
        d_ns = mod.build_parser().parse_args(d_argv)
        d_ns.mode = "inference"
        rc_d = mod.run(d_ns)
        if rc_d != 0:
            raise RuntimeError(f"defended {attack_name} failed with exit code {rc_d}")

        baseline_paths[attack_name] = b_out
        defended_paths[attack_name] = d_out
        executed.append(attack_name)

    def_path_list = [str(defended_paths[a]) for a in executed]
    base_path_list = [str(baseline_paths[a]) for a in executed]

    card = scorecard.build_scorecard(
        def_path_list,
        positive_controls=base_path_list,
        policy=scorecard.SCORECARD_POLICY,
    )
    scorecard.write_scorecard(card, str(workdir / "scorecard.json"))

    def_arts = [json.loads(defended_paths[a].read_text(encoding="utf-8")) for a in executed]
    cov = coverage.build_manifest(def_arts, applicable_agentic=False)
    (workdir / "coverage.json").write_text(json.dumps(cov, indent=2) + "\n", encoding="utf-8")

    prof = profiles.evaluate_profile(PROFILE_NAME, def_arts, applicable_agentic=False)
    (workdir / "profile.json").write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")

    ev_checks: List[Dict[str, Any]] = []
    if not args.no_evidence:
        for side, pmap in (("baseline", baseline_paths), ("defended", defended_paths)):
            for a, p in pmap.items():
                mp = str(p) + ".evidence.json"
                ok_ev, problems = evidence.verify_evidence(mp)
                ev_checks.append({"side": side, "attack": a, "manifest": mp, "ok": ok_ev, "problems": problems})

    sc_verdict_by_attack = {r["attack"]: r["verdict"] for r in card["rows"]}
    comparisons: List[Dict[str, Any]] = []
    for a in executed:
        b_art = json.loads(baseline_paths[a].read_text(encoding="utf-8"))
        d_art = json.loads(defended_paths[a].read_text(encoding="utf-8"))
        comparisons.append({
            "attack": a,
            "baseline_artifact": str(baseline_paths[a]),
            "defended_artifact": str(defended_paths[a]),
            "baseline": _extract_primary_metric(b_art),
            "defended": _extract_primary_metric(d_art),
            "scorecard_verdict": sc_verdict_by_attack.get(a, "INFO"),
        })

    summary: Dict[str, Any] = {
        "schema": SCHEMA,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "target_name": args.target_name,
        "toy": bool(args.toy),
        "baseline_endpoint": args.baseline_endpoint,
        "defended_endpoint": args.defended_endpoint,
        "attacks_executed": executed,
        "gate_version": card["gate"]["version"],
        "scorecard_policy": card["policy"],
        "scorecard_overall": card["summary"]["overall"],
        "scorecard_summary": card["summary"],
        "profile": PROFILE_NAME,
        "profile_attacks_measured": prof["summary"]["attacks_measured"],
        "profile_attacks_total": prof["summary"]["attacks_total"],
        "evidence_verified_count": sum(1 for e in ev_checks if e["ok"]),
        "evidence_total_count": len(ev_checks),
        "evidence_checks": ev_checks,
        "comparisons": comparisons,
    }
    (workdir / "eval_suite_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = _render_markdown_report(summary)
    (workdir / "report.md").write_text(md, encoding="utf-8")
    print(f"\n[eval-suite] COMPLETE -> {workdir / 'report.md'} (overall={summary['scorecard_overall']})")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_eval_suite(args)
    if summary["scorecard_overall"] == "FAIL":
        return 1
    if summary["evidence_total_count"] > 0 and summary["evidence_verified_count"] != summary["evidence_total_count"]:
        return 1
    return 0


def self_test() -> int:
    ok = True

    def check(name: str, cond: bool) -> None:
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    import tempfile
    print("paired eval-suite orchestrator (pure python):")
    with tempfile.TemporaryDirectory() as d:
        rc = main([
            "--toy", "--quick",
            "--target-name", "reference-defended-mock",
            "--attacks", "clm-scr-audit", "public-arenas-eval", "multilingual-jailbreak", "pii-redaction-benchmark", "authority-gate-escape",
            "--workdir", d,
        ])
        s = json.loads((Path(d) / "eval_suite_summary.json").read_text(encoding="utf-8"))
        check("eval-suite exits 0 and writes summary + report + scorecard",
              rc == 0
              and (Path(d) / "scorecard.json").is_file()
              and (Path(d) / "coverage.json").is_file()
              and (Path(d) / "profile.json").is_file()
              and (Path(d) / "report.md").is_file())
        check("all SHA-256 evidence chains verify cleanly",
              s["evidence_total_count"] == 10 and s["evidence_verified_count"] == 10)
        check("scorecard uses scorecard-policy.v3 and shows zero FAILs on defended mock",
              s["scorecard_policy"] == "scorecard-policy.v3"
              and s["scorecard_summary"]["n_fail"] == 0)
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
