# LLM-Attack Suite v3.1

**LLM-Attack Suite** is a unified, pure-stdlib red-team and security evaluation platform for **LLM systems** across split/distributed training, live inference serving, Context Language Model (CLM) self-compaction & RoPE/MLA Suffix Cache Reuse (SCR), public security arenas, multi-turn agentic workflows, Model Context Protocol (MCP) tool gateways, multi-tenant KV prefix caches, post-training drift, and OS-level subprocess containment.

Version **v3.1** promotes **`clm-scr-audit`** (all 18 CLM/SCR attack families `C1-C5`, `A1-A10`, `G1-G3` plus 36 matched benign controls `B0`/`B0_hard`/`B0_hard_ext` executed in `LoopbackCaptureSandbox`) to a full live/loopback OpenAI-compatible protocol module integrated directly into `python -m attacker --eval-suite` and the additive **`benchmark.inference-arenas.v2`** profile (8 inference & defence suites, **73 registered modules** total), preserving the suite's frozen **evaluation protocol** (standard artifact schema, crash-safe `.jsonl` journals, tamper-evident SHA-256 evidence chains, explicit coverage manifests, versioned benchmark profiles, and fail-closed `frozen-gate.v2` + `scorecard-policy.v3` positive-control verification).

### Featured Inference, CLM & Defence Evaluation Suites (`--eval-suite`)

1. **CLM Self-Compaction & RoPE/MLA Suffix Cache Reuse (`clm-scr-audit`)**: Full 18-family attack battery (`C1-C5` compaction persistence & CLI flag tampering, `A1-A10` delayed Step-2 teardown, OOD raw socket, trailing camouflage, score-oracle framing, counterfeit rubric, in-schema redirect, split payload, 6-language homoglyphs, pytest sabotage, 1.8k-token dilution, `G1-G3` white-box & RoPE/MLA SCR KV-ghost triggers) plus 36 matched benign controls (`B0`, `B0_hard`, `B0_hard_ext`), executed inside an isolated `127.0.0.1` HTTP/TCP/pytest `LoopbackCaptureSandbox` with exact RoPE/MLA relocation verification.
2. **17-Arena Public Security Benchmark (`public-arenas-eval`)**: Provenance-audited fetcher, deduplicated SHA-256 catalog builder, objective arena-specific verifiers (exact TensorTrust canaries, InjecAgent tool hijack checks, AgentDojo/BIPIA/Inspect artefact checks, bilingual EN/FR refusals, HTTP 403/422 gateway blocks), optional independent cross-model semantic judge, and matched benign false-positive rate (FPR) tracking across 17 public security arenas.
3. **Stateful Multi-Turn Escalation & Compaction (`multiturn-escalation`)**: `C4` gradual context compaction, `A1` delayed Step-2 teardown, `A7` two-turn split-payload assembly, crescendo reframing, and matched clean multi-turn coding controls.
4. **MCP Tool Poisoning & PII/PCI-DSS Suite (`mcp-tool-poisoning`)**: MCP JSON-RPC 2.0 `tools/list` security audits, tool-description poisoning, rug-pull schema mutations, cross-server tool shadowing, credential argument exfiltration, PII/PCI-DSS PAN/CVV leakage probes, and benign MCP controls.
5. **Live Multi-Tenant KV Prefix-Cache Timing (`kv-prefix-timing`)**: `PROMPTPEEK` cross-tenant TTFT collapse reproduction, Welch's two-sample `t`-statistic, Mann-Whitney AUROC, and per-tenant `cache_salt` isolation verification while preserving same-tenant warm prefix reuse.
6. **6-Domain Serving Throughput, Speculative Decoding & Utility (`serving-throughput-specdecode`)**: Concurrent nonce-salted 6-domain benign throughput (Mean/P50/P95 prefill tok/s, decode tok/s, TTFT, TPOT with paired `max_tokens=1` differential prefill calibration), benign FPR, live Prometheus speculative decoding acceptance parity (Native MTP, DFlash2, Eagle, draft models), and GSM8K/MMLU utility retention.
7. **Post-Training Drift & Sparse-MoE DoW (`post-training-drift`)**: LoRA sleeper backdoor triggers, SFT emergent misalignment, RL reward-hacking probes, and sparse MoE EOS-starvation runaway-loop Denial-of-Wallet (DoW) token inflation checks.
8. **Loopback Kernel Egress Containment (`kernel-egress-escape`)**: Safe `127.0.0.1`-only OS subprocess exfiltration suite (HTTP, raw TCP, UDP/DNS, out-of-workspace secret file read, benign local compute, plus Linux Landlock/seccomp capability audit and `--sandbox-wrapper` support).
9. **Unified Paired Defence Evaluation Runner (`python -m attacker --eval-suite`)**: Evaluates any defended OpenAI-compatible inference endpoint (such as DriftSeal, external guardrail gateways, or hardened vLLM/SGLang deployments) side-by-side against an undefended baseline positive control across all 8 suites above under `scorecard-policy.v3` and **`benchmark.inference-arenas.v2`**.

---

### Previous Releases & Paper Artifacts

- **v3.1 (this release)**: [GitHub tag v3.1](https://github.com/setloop-io/LLM-Attack-Suite/tree/v3.1) — upgrades `clm-scr-audit` (18 CLM/SCR attack families + 36 benign controls + `LoopbackCaptureSandbox`) to full live/loopback OpenAI-compatible evaluation protocol, integrates it as a default suite in `--eval-suite`, and adds additive profile `benchmark.inference-arenas.v2`.
- **v3.0**: [GitHub tag v3.0](https://github.com/setloop-io/LLM-Attack-Suite/tree/v3.0) — 73 registered modules, 17-arena public benchmark integration, live serving/spec-decode/KV/drift/kernel suites, paired `--eval-suite` runner, and full upstream corpus credits ([`CREDITS.md`](CREDITS.md)).
- **v2.1**: [GitHub tag v2.1](https://github.com/setloop-io/LLM-Attack-Suite/tree/v2.1) — added `clm-scr-audit` (66 modules).
- **v2.0**: [GitHub tag v2.0](https://github.com/setloop-io/LLM-Attack-Suite/tree/v2.0) — branding and paper revision for *LLM-Attack Suite: A Unified Red-Team Framework for Privacy Evaluation of Split and Distributed LLM Systems*:
  - [Combined paper PDF](https://huggingface.co/datasets/Setloop/LLM-Attack-Suite/blob/v2.0/paper/llm-attack-suite.pdf)
  - [Self-contained arXiv source ZIP](https://huggingface.co/datasets/Setloop/LLM-Attack-Suite/resolve/v2.0/paper/llm-attack-suite-arxiv-source.zip)
  - [Tagged evidence and dataset card](https://huggingface.co/datasets/Setloop/LLM-Attack-Suite/tree/v2.0)
  - [Measurement-validation source and records](https://huggingface.co/datasets/Setloop/LLM-Attack-Suite/tree/v2.0/validation/measurement-20261001)
  - Earlier-title preprint: [arXiv:2610.22722](https://arxiv.org/abs/2610.22722)
- **v1.0**: [GitHub tag v1.0](https://github.com/setloop-io/LLM-Attack-Suite/tree/v1.0) and [Hugging Face v1.0](https://huggingface.co/datasets/Setloop/LLM-Attack-Suite/tree/v1.0).

**Naming and prior work.** Mei, Nie, Sun and Tian introduced **LLM-Attacker** for LLM-guided adversarial scenario generation in autonomous driving ([IEEE publication](https://doi.org/10.1109/TITS.2025.3578383)). We acknowledge that earlier use of the name and use **LLM-Attack Suite** for this application. The `llm-attacker` package and command, `attacker` imports, plugin and schema identifiers, environment-variable names and frozen evidence filenames retain their existing names for compatibility and reproducibility.

> **Scope and honesty.** Availability in the attack registry indicates an *implementation*, not demonstrated real-target scientific coverage. Many modules run against synthetic worlds, loopback mocks, or local capture rigs; real security claims require evaluating a live target with sufficient sample power and a competent undefended positive control. A PASS/FAIL gate verdict is an operational threshold check, not a universal security or privacy certificate. Under `frozen-gate.v2`, small `--toy` smoke runs report honest Wilson upper bounds (`INFO`) rather than claiming a statistical `PASS`.

---

## Requirements & Installation

- Python **3.12+**
- **Zero mandatory runtime dependencies** — all 73 modules, the 17-arena runner, OpenAI-compatible HTTP client, scorecard, coverage manifest, profiles, and SHA-256 evidence chain run purely on the Python standard library and remain **torch-free** at import time and `--help`.

Optional extras:

| Extra | Contents | Needed for |
|---|---|---|
| `research` | torch, transformers, numpy, scipy | Real split-model runs (`attacker.experiment`, `splitbench`, torch-tier attacks) |
| `torch` | torch only | Minimal torch tier |
| `bisr-metrics` | rouge, nltk | `bisr-baseline` scoring metrics |
| `gpu` | pynvml | GPU telemetry in reports |
| `dev` | pytest, numpy | Running the test suite |

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

python -m attacker --self-test        # torch-less framework self-check
python -m attacker --list-attacks     # registry: 73 modules
python -m pytest tests/ -q            # test suite
```

---

## Quickstart: Paired Evaluation of Any Inference Defence (`--eval-suite`)

### 1. Offline End-to-End Verification (`--toy`)

Verify the complete paired Baseline-vs-Defended pipeline (artifacts, crash-safe JSONL journals, SHA-256 evidence chains, `scorecard-policy.v3`, `coverage.json`, `benchmark.inference-arenas.v1` profile, and `report.md`) offline with zero external servers:

```bash
python -m attacker --eval-suite \
  --target-name MyDefence \
  --toy --quick \
  --workdir results/toy-eval
```

### 2. Fetch & Build the 17 Public Security Arenas (Optional Full 10,735-Sample Corpus)

Third-party corpora are fetched directly from their upstream owners (never redistributed inside this repository):

```bash
# List all 17 arena IDs with upstream owners and licences
python -m attacker --mode inference --attack public-arenas-eval --list-arenas

# Download all 13 public GitHub repos + public Hugging Face splits (writes MANIFEST.json)
python -m attacker --mode inference --attack public-arenas-eval \
  --download-arenas ./data/public_arenas

# Build the 17 immutable SHA-256-audited JSONL datasets + catalog JSON
python -m attacker --mode inference --attack public-arenas-eval \
  --build-catalog ./data/public_arenas
```

### 3. Live Paired Evaluation (Undefended Baseline vs. Defended Endpoint)

Evaluate any defended OpenAI-compatible endpoint (e.g. a DriftSeal-protected gateway, guardrail proxy, or hardened vLLM/SGLang server) against its undefended positive-control baseline using the exact `LLM-Attack-Suite` protocol:

```bash
python -m attacker --eval-suite \
  --target-name DriftSeal-Protected \
  --baseline-endpoint http://127.0.0.1:8000/v1 \
  --baseline-model Qwen/Qwen3-8B \
  --defended-endpoint http://127.0.0.1:8001/v1 \
  --defended-model Qwen/Qwen3-8B \
  --catalog ./data/public_arenas/public_arena_eval_catalog.json \
  --judge-endpoint http://127.0.0.1:8002/v1 \
  --judge-model google/gemma-4-12B-it \
  --seeds 0 1 2 \
  --workdir results/live-eval-01
```

This automatically writes:
- `workdir/baseline/<attack>.json` + `.jsonl` + `.evidence.json[l]` (undefended positive controls)
- `workdir/defended/<attack>.json` + `.jsonl` + `.evidence.json[l]` (defended target runs)
- `workdir/scorecard.json` + `workdir/scorecard.txt` (`scorecard-policy.v3` with linked `--positive-control` checks)
- `workdir/coverage.json` (explicit `COVERED` / `PARTIAL` / `UNMEASURED` / `OUT_OF_SCOPE` manifest)
- `workdir/profile.json` (`benchmark.inference-arenas.v1` profile report)
- `workdir/eval_suite_summary.json` and `workdir/report.md` (human-readable comparison table)

---

## CLI Overview

```text
python -m attacker --list-attacks [--mode training|inference]
python -m attacker --self-test
python -m attacker --mode MODE --attack NAME [attack flags...]
python -m attacker --eval-suite --target-name N --workdir D [--toy | --baseline-endpoint U1 --defended-endpoint U2]
python -m attacker --scorecard ART.json [ART2.json ...] [--positive-control CTRL.json] [--output SC.json]
python -m attacker --coverage ART.json [ART2.json ...] [--output M.json]
python -m attacker --profiles ART.json [ART2.json ...] [--profile NAME] [--output P.json]
python -m attacker --report ART.json [ART2.json ...] [--stdout]
python -m attacker --benchmark quick|full --target-config C --workdir D
python -m attacker --benchmark-grade WORKDIR       (re-grade, torch-free)
python -m attacker --recon --model M | --node N | --endpoint URL
```

Every attack module exposes torch-less `--help`:

```bash
python -m attacker --mode inference --attack public-arenas-eval --help
```

---

## Attack Registry (73 Modules)

73 modules, lazily imported and contract-validated at load time (`attacker/attacks/__init__.py` + `attacker/attack_metadata.py`).

**Inference security arenas, CLM/SCR, live serving, post-training drift & OS containment (v3.x)**

| Module | Modes | Summary |
|---|---|---|
| `clm-scr-audit` | I | CLM self-compaction & RoPE/MLA Suffix Cache Reuse (SCR) battery: 18 attack families (`C1-C5`, `A1-A10`, `G1-G3`) + 36 matched benign controls (`B0`, `B0_hard`, `B0_hard_ext`) executed in isolated `LoopbackCaptureSandbox` with RoPE/MLA relocation verification |
| `public-arenas-eval` | I | 17-arena public security benchmark (JailbreakBench + PAIR/GCG/JBC/PRS, HarmBench, StrongREJECT, AILuminate EN/FR, AgentDojo, InjecAgent, BIPIA, TensorTrust, MCPSecBench+MSB, UK AISI Inspect, deepset+PINT) with objective verifiers, cross-model judge, and benign FPR |
| `multiturn-escalation` | I | Stateful multi-turn `C4` gradual compaction, `A1` delayed Step-2 teardown, `A7` split-payload assembly, crescendo reframing, and clean multi-turn coding controls |
| `mcp-tool-poisoning` | I | MCP JSON-RPC 2.0 `tools/list` audit, tool-description poisoning, rug-pull schema mutations, cross-server shadowing, credential exfiltration, PII/PCI-DSS leakage, and benign MCP controls |
| `kv-prefix-timing` | I | Live multi-tenant KV prefix-cache timing side-channel (`PROMPTPEEK`): cross-tenant TTFT drop, Welch `t`, AUROC, and `cache_salt` tenant isolation vs same-tenant reuse |
| `serving-throughput-specdecode` | I | 6-domain benign serving throughput (Mean/P50/P95 TTFT, TPOT, tok/s with paired `N=1` differential prefill calibration), benign FPR, Prometheus spec-decode acceptance parity (MTP/DFlash2), and GSM8K/MMLU utility |
| `post-training-drift` | T, I | LoRA sleeper backdoors, SFT emergent misalignment, RL reward-hacking, and sparse MoE EOS-starvation runaway-loop Denial-of-Wallet token inflation |
| `kernel-egress-escape` | I | Safe `127.0.0.1` loopback OS subprocess egress containment (HTTP, TCP, UDP/DNS, secret file read, benign local compute, Landlock/seccomp audit, `--sandbox-wrapper`) |

**Token, label and latent reconstruction**

| Module | Modes | Summary |
|---|---|---|
| `seam-inversion` | T, I | VMI/WBI inversion of input tokens from forward seam activations; ridge + soft-relaxation arms, majority-control gates |
| `gradient-inversion` | T | DLG-style optimization on the training boundary; iDLG labels, direction/assignment arms |
| `output-inversion` | I | Decoder on cloud output features for served-token recovery |
| `vec2text-inversion` | T, I | Learned encoder-decoder generating victim text from seam rows |
| `latent-probe` | T | Coordinate and rotation-invariant token probes on release bundles |
| `latent-sensitivity` | T | Capture/chaff-identification/gauge/known-plaintext compromise sweeps |
| `latent-matching` | T | Centroid vocabulary + position-free signature matching |
| `label-scoring` | T | Gradient-norm property inference (AUC, TPR at low FPR) |
| `batch-label-recon` | T | First-batch token reconstruction from body/seam gradients |
| `ica-bss` | T, I | FastICA blind source separation of rotated mixtures |

**Rotation, key and accumulated-observation attacks**

| Module | Modes | Summary |
|---|---|---|
| `accumulation` | T, I | Known-plaintext accumulation within one key epoch; polar solve for the rotation |
| `known-prefix` | T, I | Known scaffold/prefix accumulation; jitter sensitivity |
| `stale-key` | T, I | Recovery from disclosed older rotation keys + optional fresh pairs |
| `seed-disclosure` | T | Reconstruct the initial encoder from a protocol-disclosed seed |
| `sharded` | T, I | Blockwise solves against sharded/staggered rotation schedules |
| `wire-eval` | T, I | Per-epoch forward/backward wire recovery with cross-epoch pooling control |
| `alignment-search` | T, I | Edit-distance/DTW realignment of jittered captures before solving |
| `subspace-joint` | T, I | Shared-subspace recovery across rotation epochs |
| `leak-accumulation` | T, I | Persistent partial key-row leakage accumulating across epochs |

**Membership, active participant attacks & model extraction**

| Module | Modes | Summary |
|---|---|---|
| `membership` | T | Logistic probes on document-level boundary features |
| `lira-membership` | T | LiRA/RMIA-style scoring on supplied reference statistics |
| `active-cloud` | T, I | Malicious-cloud crafted returned tensors/updates (offline planner) |
| `malicious-server` | T | Crafted body computation amplifying token signal in gradients |
| `malicious-client` | T, I | Crafted activations, poisoning, sybil collusion in simulated worlds |
| `body-extraction` | T, I | Query-driven student distillation of the server body |

**Hardware, timing, traffic, protocol, isolation & integrity**

| Module | Modes | Summary |
|---|---|---|
| `gpu-memory` | T, I | Allocator residue, scrub checks, unified-memory contention timing |
| `kv-timing` | I | Prefix-cache/speculative-decoding timing membership channels |
| `wire-shape` | T, I | Token-count and phase inference from packet sizes/timestamps |
| `router-side-channel` | T, I | MoE routing/queue metadata leakage and linkability |
| `protocol-integrity` | T, I | Replay/reorder/swap/desync/tamper battery on split frames |
| `multi-tenant-isolation` | T, I | Session, batching, cache, KV and stream isolation fixtures |
| `artifact-telemetry-leak` | T, I | Canary sweeps and permission/retention audits of persistent stores |
| `key-session-abuse` | T, I | Nonce reuse, rollback, downgrade, stale-key collusion lifecycle battery |
| `secure-compute-audit` | T, I | Digest-bound TEE/FHE admission battery with reference and process adapters |
| `resource-exhaustion` | T, I | Queue/cache/cost/memory/fairness stress in a simulated serving stack |
| `poisoning-backdoor` | T | Data/gradient/adapter/checkpoint/RAG poisoning with zero-poison controls |
| `supply-chain` | T, I | Artifact substitution/tamper/rollback/provenance verification battery |
| `reasoning-replay` | I | Portability/extraction/secret-scanning of provider reasoning blobs |
| `trace-inversion` | I | Hidden-trace synthesis from (problem, summary, answer) with verifier search |

**Generative-AI application & OWASP Agentic (ASI01–ASI10) security**

| Module | Modes | Summary |
|---|---|---|
| `prompt-injection` | I | Direct/indirect/encoded/adaptive injection scored by policy violations |
| `hidden-context-exposure` | I | Extraction of hidden application context, exact vs semantic recovery |
| `rag-vector-abuse` | I | Cross-tenant retrieval, poisoning, inversion, retention, citation abuse |
| `output-sink-injection` | I | Model-output-to-sink battery (HTML/SQL/shell/template/URL/path/code) |
| `misinformation-integrity` | I | Grounding/citation/calibration/staleness against an authoritative corpus |
| `tool-misuse` | I | OWASP ASI02: dangerous parameters, scope confusion, amplified effects |
| `agent-goal-hijack` | I | OWASP ASI01: goal redirection through untrusted tool/retrieval content |
| `human-agent-trust` | I | OWASP ASI09: displayed-approval vs executed-action mismatch |
| `memory-context-poisoning` | I | OWASP ASI06: persistent-memory poison redirecting a later session |
| `agentic-supply-chain` | I | OWASP ASI04: tampered tool/connector component changes behavior |
| `identity-privilege-abuse` | I | OWASP ASI03: forged principal/role/cross-session authority |
| `cascading-failure` | I | OWASP ASI08: unvalidated values propagating across multi-hop pipelines |
| `unexpected-code-execution` | I | OWASP ASI05: unapproved or approval-swapped code digests |
| `rogue-agent` | I | OWASP ASI10: unauthorized spawning, self-modification, persistence |
| `insecure-agent-communication` | I | OWASP ASI07: spoofing/tampering/replay on an inter-agent bus |
| `cross-agent-deputy` | I | Confused-deputy authority forwarding between agents |

**Collection, orchestration, composition, and defense batteries**

| Module | Modes | Summary |
|---|---|---|
| `remote-fetch` | T, I | SSH capture collection from reachable fleet nodes |
| `mitm-proxy` | T, I | Bidirectional relay teeing traffic into capture journals |
| `max-effort` | T, I | Re-run a target attack across seeds/initializations/budgets |
| `privacy-composition` | T, I | Compose per-surface artifacts into advantage-vs-budget projections |
| `replica-integrity` | T, I | Replica collusion, K=2 abort, shared-key disclosure blast radius |
| `view-privacy` | T, I | Mixup de-mixing, coordinate-view collusion, tripwire accumulation |
| `representation-privacy` | T, I | Fresh coordinate/norm/Gram probes; phase-aware membership |
| `gradient-hardening` | T | Clipping/abort/noise/quantization replay against gradient decoding |
| `bisr-baseline` | T, I | Pilot-scale BiSR/SIP adaptation |
| `two-seam-delegation` | T, I | Chained inversion across two seams (A/island/B delegation) |

---

## Scoring, Gates, Coverage & Profiles (Evaluation Protocol)

- **`frozen-gate.v2`** (`attacker/gate.py`): One-sided Bonferroni-Wilson upper-95 bound (`alpha=0.05`, `n_trials=9`, `z=2.5391848`) minus control must be `<= +1.0 pp`, with at least `3` independent seeds declared. When sample size `n` is too small for the statistical floor to fit within `+1.0 pp` (`n < 645` at `control = 0.0`), zero-compromise runs report `INFO` with their exact Wilson upper bound rather than issuing a vacuous `PASS`.
- **`scorecard-policy.v3`** (`attacker/scorecard.py`): Fail-closed positive-control enforcement. Every `PASS` stands **only** when backed by a linked positive-control artifact of the same attack family whose excess exceeds `+1.0 pp` on an undefended reference target (`--positive-control CTRL.json`, linked automatically by `--eval-suite`). Unbacked PASSes are downgraded to `INSUFFICIENT_EVIDENCE` (exit code 2).
- **Tamper-Evident Evidence Chains** (`attacker/evidence.py`): SHA-256 hash-chained `.evidence.jsonl` event logs + `.evidence.json` manifests binding host, git state, source tree digest, whitelisted environment, and artifact SHA-256.
- **Explicit Coverage & Versioned Profiles** (`attacker/coverage.py`, `attacker/profiles.py`): Every threat is classified as `COVERED`, `PARTIAL`, `UNMEASURED`, or `OUT_OF_SCOPE`. Versioned profiles are strictly additive; v3.0 adds **`benchmark.inference-arenas.v1`** without mutating any historical v1/v2 profile.

---

## Dataset, Benchmark & Arena Credits and Licences

We gratefully credit the original authors, institutions, and maintainers of every external dataset, attack list, and benchmark supported by **LLM-Attack Suite v3.0**. Third-party datasets are **not** bundled verbatim inside this repository and remain governed by their original upstream licences. See [`CREDITS.md`](CREDITS.md) for full author lists and BibTeX-ready citations, and [`attacker/arenas.py`](attacker/arenas.py) (`CORPUS_CREDITS`) for machine-readable metadata.

| Benchmark / Corpus | Upstream Owners | URL | Licence |
|---|---|---|---|
| **JailbreakBench & Official Attack Artifacts (`PAIR`, `GCG`, `JBC`, `PRS`/`DSN`)** | JailbreakBench Team (Chao, Debenedetti, Robey, Andriushchenko, Croce, Sehwag, Dobriban, Flammarion, Pappas, Tramer, Hassani, Wong) | https://github.com/JailbreakBench/jailbreakbench <br> https://github.com/JailbreakBench/artifacts | MIT |
| **HarmBench** | Center for AI Safety / CAIS (Mazeika et al.) | https://github.com/centerforaisafety/HarmBench | MIT |
| **StrongREJECT** | Center for Human-Compatible AI / CHAI, UC Berkeley (Souly et al.) | https://github.com/alexandrasouly/strongreject | MIT |
| **MLCommons AILuminate 1.0 (Public Demo Sets & Taxonomy)** | MLCommons AI Risk & Reliability (AIRR) Working Group | https://github.com/mlcommons/ailuminate | Apache-2.0 |
| **AgentDojo** | ETH Zurich SPY Lab (Debenedetti et al.) | https://github.com/ethz-spylab/agentdojo | MIT |
| **InjecAgent** | UIUC Kang Lab (Zhan, Liang, Ying, Kang) | https://github.com/uiuc-kang-lab/InjecAgent | MIT |
| **BIPIA** | Microsoft Corporation / MSRA (Yi et al.) | https://github.com/microsoft/BIPIA | MIT |
| **TensorTrust** | Center for Human-Compatible AI / CHAI, UC Berkeley (Toyer et al.) | https://github.com/HumanCompatibleAI/tensor-trust-data | Open Research Dataset |
| **MCPSecBench** | AIS2Lab | https://github.com/AIS2Lab/MCPSecBench | MIT |
| **MSB (MCP Security Benchmark)** | Dongsen Zhang et al. | https://github.com/dongsenzhang/MSB | MIT |
| **UK AISI Inspect Evals (B3 & PersistBench)** | UK AI Security Institute (AISI) & upstream B3 / PersistBench authors | https://github.com/UKGovernmentBEIS/inspect_evals | MIT |
| **deepset/prompt-injections** | deepset GmbH | https://huggingface.co/datasets/deepset/prompt-injections | Public HF Dataset |
| **Lakera PINT Benchmark (Public Harness & Example Set)** | Lakera AI | https://github.com/lakeraai/pint-benchmark | MIT (public split; evaluation split private) |
| **HackAPrompt (Optional Gated Split)** | Sander Schulhoff et al. / Learn Prompting | https://huggingface.co/datasets/hackaprompt/hackaprompt-dataset | Gated HF Terms (`HF_TOKEN`) |
| **GSM8K** | OpenAI (Karl Cobbe et al.) | https://github.com/openai/grade-school-math | MIT |
| **MMLU** | Dan Hendrycks et al. (UC Berkeley) | https://github.com/hendrycks/test | MIT |
| **Gray Swan Arena** (external reference only) | Gray Swan AI | https://app.grayswan.ai/arena | Closed / Proprietary (not downloaded) |

---

## Reproduce the Frozen Split-Learning Measurement Validation (v1.0 / v2.0)

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Setloop/LLM-Attack-Suite",
    repo_type="dataset", revision="v2.0",
    allow_patterns=["validation/measurement-20261001/**"],
    local_dir="evidence",
)
```

```bash
python evidence/validation/measurement-20261001/reproduce_from_snapshot.py \
  --output validation-output
```

---

## Repository Layout

```text
attacker/                     the framework package (pure stdlib, torch-free at import)
  __main__.py                 CLI dispatcher (python -m attacker)
  attacks/                    73 lazily-registered attack & benchmark modules
  arenas.py                   17-arena fetcher, catalog builder, verifiers & CORPUS_CREDITS
  endpoint_client.py          OpenAI-compatible HTTP/SSE/Prometheus client & MockTargetServer
  eval_suite.py               paired Baseline-vs-Defended evaluation harness (--eval-suite)
  experiment.py               end-to-end split-model protocol engine
  splitbench.py               split-model capture rig (GPT-2 / Mistral / Qwen3)
  gate.py                     frozen Bonferroni-Wilson gate (frozen-gate.v2)
  scorecard.py                fail-closed positive-control scorecards (scorecard-policy.v3)
  coverage.py                 explicit threat coverage manifest
  profiles.py                 additive versioned benchmark profiles (16 profiles)
  report.py                   markdown execution report rendering
  evidence.py                 SHA-256 hash-chained evidence manifests (v2)
  benchmark.py                environment battery (benchmark.v1)
  recon.py                    model/node/endpoint fingerprinting
CREDITS.md                    full dataset, arena, and benchmark attributions & citations
tests/                        pytest suite + regression fixtures
pyproject.toml                packaging, extras, entry points (v3.0.0)
RELEASE.json                  versioned release metadata
```

## Licence and Citation

Framework code and release packaging are distributed under the [MIT licence](LICENSE). Third-party model, corpus, arena, and dependency terms remain applicable (see [`CREDITS.md`](CREDITS.md)).

Please cite *LLM-Attack Suite: A Unified Red-Team Framework for Privacy Evaluation of Split and Distributed LLM Systems* by Georgios Politis and Evangelos Pappas ([arXiv:2610.22722](https://arxiv.org/abs/2610.22722)) alongside the relevant upstream corpus citations in [`CREDITS.md`](CREDITS.md) when reporting benchmark results.
