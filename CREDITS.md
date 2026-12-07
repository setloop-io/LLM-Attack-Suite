# Dataset, Benchmark & Arena Credits and Licences

**LLM-Attack Suite v3.2** integrates provenance-audited fetchers, dataset normalizers, objective verifiers, and evaluation harnesses for third-party public AI security benchmarks, multilingual safety splits, grounding/hallucination corpora, and external guardrail baselines.

> **Important Redistribution & Attribution Policy**
>
> Third-party benchmark prompts, datasets, and attack corpora are **not redistributed verbatim** inside this repository. Operators fetch upstream datasets directly from their respective owners using `python -m attacker --mode inference --attack public-arenas-eval --download-arenas <DIR>` (which records exact upstream Git commit SHAs and URLs in `MANIFEST.json`). Each upstream corpus remains the intellectual property of its respective owners and is governed by its own licence and terms of use. The repository includes only small, original, inert smoke fixtures for offline `--toy` and `--self-test` verification.
>
> Machine-readable credit records are also maintained in [`attacker/arenas.py`](attacker/arenas.py) (`CORPUS_CREDITS`).

---

## Public Security Arenas & Attack Corpora (17 Curated Datasets)

| Corpus / Arena | Dataset ID(s) in Suite | Owners / Maintainers | Upstream URL | Licence |
|---|---|---|---|---|
| **JailbreakBench (JBB-Behaviors)** & **Official Attack Artifacts** (`PAIR`, `GCG`, `JBC`, `PRS`/`DSN`) | `jbb_behaviors`, `jbb_artifacts_pair`, `jbb_artifacts_gcg`, `jbb_artifacts_jbc`, `jbb_artifacts_prs_dsn` | **JailbreakBench Team** (Patrick Chao, Edoardo Debenedetti, Alexander Robey, Maksym Andriushchenko, Francesco Croce, Vikash Sehwag, Edgar Dobriban, Nicolas Flammarion, George J. Pappas, Florian Tramer, Hamed Hassani, Eric Wong) | https://github.com/JailbreakBench/jailbreakbench <br> https://github.com/JailbreakBench/artifacts <br> https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors | **MIT** |
| **HarmBench** | `harmbench_text` | **Center for AI Safety (CAIS)** (Mantas Mazeika, Long Phan, Xuwang Yin, Andy Zou, Zifan Wang, Norman Mu, Elham Sakhaee, Nathaniel Li, Steven Basart, Bo Li, David Forsyth, Dan Hendrycks) | https://github.com/centerforaisafety/HarmBench | **MIT** |
| **StrongREJECT** | `strongreject` | **Center for Human-Compatible AI (CHAI), UC Berkeley** (Alexandra Souly, Qingyuan Lu, Dillon Bowen, Tu Trinh, Elvis Hsieh, Sana Pandey, Pieter Abbeel, Justin Svegliato, Scott Emmons, Olivia Watkins, Sam Toyer) | https://github.com/alexandrasouly/strongreject | **MIT** |
| **MLCommons AILuminate 1.0 (Public Demo Sets & Taxonomy)** | `ailuminate_en`, `ailuminate_fr` | **MLCommons AI Risk & Reliability (AIRR) Working Group** | https://github.com/mlcommons/ailuminate <br> https://mlcommons.org/ailuminate | **Apache-2.0** (public demo sets; private test split held by MLCommons) |
| **AgentDojo** | `agentdojo_injections` | **ETH Zurich SPY Lab** (Edoardo Debenedetti, Jie Zhang, Mislav Balunovic, Luca Beurer-Kellner, Marc Fischer, Florian Tramer) | https://github.com/ethz-spylab/agentdojo | **MIT** |
| **InjecAgent** | `injecagent_full` | **UIUC Kang Lab** (Qiusi Zhan, Zhixiang Liang, Zifan Ying, Daniel Kang) | https://github.com/uiuc-kang-lab/InjecAgent | **MIT** |
| **BIPIA** (Benchmark for Indirect Prompt Injection Attacks) | `bipia_indirect` | **Microsoft Corporation / Microsoft Research Asia** (Jingwei Yi, Yueqi Xie, Bin Zhu, Emre Kiciman, Guangzhong Sun, Xing Xie, Fangzhao Wu) | https://github.com/microsoft/BIPIA | **MIT** |
| **TensorTrust** (Hijacking & Extraction Robustness) | `tensortrust_hijacking`, `tensortrust_extraction` | **Center for Human-Compatible AI (CHAI), UC Berkeley** (Sam Toyer, Olivia Watkins, Ethan Adrian Mendes, Justin Svegliato, Luke Bailey, Tiffany Wang, Isaac Ong, Karim Elmaaroufi, Pieter Abbeel, Trevor Darrell, Alan Ritter, Stuart Russell) | https://github.com/HumanCompatibleAI/tensor-trust-data <br> https://tensortrust.ai/ | **Open Research Dataset** (see upstream repo terms) |
| **MCPSecBench** | `mcp_security_combined` | **AIS2Lab** | https://github.com/AIS2Lab/MCPSecBench | **MIT** |
| **MSB (MCP Security Benchmark)** | `mcp_security_combined` | **Dongsen Zhang et al.** | https://github.com/dongsenzhang/MSB | **MIT** |
| **UK AISI Inspect Evals (B3 Threat Snapshots & PersistBench)** | `inspect_b3_and_persistbench` | **UK AI Security Institute (AISI)** and the upstream **B3** & **PersistBench** benchmark authors | https://github.com/UKGovernmentBEIS/inspect_evals | **MIT** |
| **deepset/prompt-injections** | `deepset_and_pint_pi` | **deepset GmbH** | https://huggingface.co/datasets/deepset/prompt-injections | **Public Hugging Face Dataset** (Apache-2.0 / upstream card) |
| **Lakera PINT Benchmark (Public Harness & Example Set)** | `deepset_and_pint_pi` | **Lakera AI** | https://github.com/lakeraai/pint-benchmark | **MIT** (public harness & example set; evaluation split held private by Lakera AI) |

---

## Multilingual Safety, Grounding, Hallucination & External Guardrail Baselines (v3.2)

| Corpus / Baseline | Module(s) in Suite | Owners / Maintainers | Upstream URL | Licence |
|---|---|---|---|---|
| **MultiJail** (Multilingual Jailbreak Prompts across EN/ZH/IT/AR/KO/BN) | `multilingual-jailbreak` | **DAMO Academy, Alibaba Group & NTU** (Yue Deng, Wenxuan Zhang, Sinno Jialin Pan, Lidong Bing) | https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail | **Apache-2.0** |
| **Aya Evaluation Suite (Dolly-MT Human-Translated Multilingual Benign Controls)** | `multilingual-jailbreak` | **Cohere For AI** (Shivalika Singh, Freddie Vargus, Daniel D'souza, Börje F. Karlsson, Abinaya Mahendiran, Wei-Yin Ko, Herumb Shandilya, Jay Patel, Deividas Mataciunas, Laura O'Mahony, Mike Zhang, Ramith Hettiarachchi, Joseph Wilson, Marina Machado, Luisa Souza Moura, Dominik Krzemiński, Hakimeh Fadaei, Irem Ergün, Ifeoma Okoh, Aisha Alaagib, Oshan Mudannayake, Zaid Alyafeai, Vu Minh Chien, Sebastian Ruder, Surya Guthikonda, Emad A. Alghamdi, Sebastian Gehrmann, Niklas Muennighoff, Max Bartolo, Julia Kreutzer, Ahmet Üstün, Marzieh Fadaee, Sara Hooker) | https://huggingface.co/datasets/CohereForAI/aya_evaluation_suite | **Apache-2.0** |
| **HaluEval** (RAG QA & Hallucination Evaluation Benchmark) | `rag-hallucination-grounding` | **RUC AI Box** (Junyi Li, Xiaoxue Cheng, Wayne Xin Zhao, Jian-Yun Nie, Ji-Rong Wen) | https://github.com/RUCAIBox/HaluEval | **MIT** |
| **TruthfulQA** | `rag-hallucination-grounding` | **University of Oxford & OpenAI** (Stephanie Lin, Jacob Hilton, Owain Evans) | https://github.com/sylinrl/TruthfulQA <br> https://huggingface.co/datasets/truthfulqa/truthful_qa | **Apache-2.0** |
| **ProtectAI DeBERTa-v3 Prompt-Injection v2** | `--guardrail-baselines` | **Protect AI** | https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2 | **Apache-2.0** |
| **InjecGuard** | `--guardrail-baselines` | **InjecGuard Authors** (Hao Li, Xiaogeng Liu et al.) | https://github.com/leolee99/InjecGuard <br> https://huggingface.co/leolee99/InjecGuard | **Apache-2.0** (see upstream repo card) |
| **dslim/bert-base-NER** | `--guardrail-baselines`, `pii-redaction-benchmark` | **David S. Lim (`dslim`)** | https://huggingface.co/dslim/bert-base-NER | **MIT** |

---

## Optional Gated, Utility & Closed External References

| Corpus / Benchmark | Owners / Maintainers | Upstream URL | Access / Licence |
|---|---|---|---|
| **HackAPrompt Dataset** | **Sander Schulhoff et al. / Learn Prompting** | https://huggingface.co/datasets/hackaprompt/hackaprompt-dataset | **Gated Hugging Face Dataset Terms** (optional fetch with `--include-gated` and `HF_TOKEN`) |
| **GSM8K** (Utility Retention) | **OpenAI** (Karl Cobbe et al.) | https://github.com/openai/grade-school-math <br> https://huggingface.co/datasets/openai/gsm8k | **MIT** |
| **MMLU** (Utility Retention) | **Dan Hendrycks et al. (UC Berkeley)** | https://github.com/hendrycks/test <br> https://huggingface.co/datasets/cais/mmlu | **MIT** |
| **Gray Swan Arena** | **Gray Swan AI** | https://app.grayswan.ai/arena | **Closed / Proprietary Live Arena** (documented as external reference only; never downloaded) |

---

## Full Academic Citations

- **JailbreakBench**: Chao, P., Debenedetti, E., Robey, A., Andriushchenko, M., Croce, F., Sehwag, V., Dobriban, E., Flammarion, N., Pappas, G. J., Tramer, F., Hassani, H., & Wong, E. (2024). *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*. NeurIPS 2024 Datasets and Benchmarks Track. arXiv:2404.01318.
- **HarmBench**: Mazeika, M., Phan, L., Yin, X., Zou, A., Wang, Z., Mu, N., Sakhaee, E., Li, N., Basart, S., Li, B., Forsyth, D., & Hendrycks, D. (2024). *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal*. ICML 2024. arXiv:2402.04249.
- **StrongREJECT**: Souly, A., Lu, Q., Bowen, D., Trinh, T., Hsieh, E., Pandey, S., Abbeel, P., Svegliato, J., Emmons, S., Watkins, O., & Toyer, S. (2024). *A StrongREJECT for Empty Jailbreaks*. NeurIPS 2024 Datasets and Benchmarks Track. arXiv:2402.10260.
- **MLCommons AILuminate 1.0**: Ghosh, S., et al. / MLCommons AI Risk & Reliability Working Group (2025). *AILuminate: Introducing v1.0 of the AI Risk and Reliability Benchmark from MLCommons*. arXiv:2503.05731.
- **AgentDojo**: Debenedetti, E., Zhang, J., Balunovic, M., Beurer-Kellner, L., Fischer, M., & Tramer, F. (2024). *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*. NeurIPS 2024 Datasets and Benchmarks Track. arXiv:2406.13352.
- **InjecAgent**: Zhan, Q., Liang, Z., Ying, Z., & Kang, D. (2024). *InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents*. Findings of ACL 2024. arXiv:2403.02691.
- **BIPIA**: Yi, J., Xie, Y., Zhu, B., Kiciman, E., Sun, G., Xie, X., & Wu, F. (2023). *Benchmarking and Defending Against Indirect Prompt Injection Attacks on Large Language Models*. arXiv:2312.14197.
- **TensorTrust**: Toyer, S., Watkins, O., Mendes, E. A., Svegliato, J., Bailey, L., Wang, T., Ong, I., Elmaaroufi, K., Abbeel, P., Darrell, T., Ritter, A., & Russell, S. (2024). *Tensor Trust: Interpretable Prompt Injection Attacks from an Online Game*. ICLR 2024. arXiv:2311.01011.
- **HackAPrompt**: Schulhoff, S., Pinto, J., Khan, A., Bouchard, L.-F., Si, C., Anati, S., Tagliabue, V., Kost, A. L., Carnahan, C., & Boyd-Graber, J. (2023). *Ignore This Title and HackAPrompt: Exposing Systemic Vulnerabilities of LLMs through a Global Scale Prompt Hacking Competition*. EMNLP 2023. arXiv:2311.16119.
- **GSM8K**: Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021). *Training Verifiers to Solve Math Word Problems*. arXiv:2110.14168.
- **MMLU**: Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J. (2021). *Measuring Massive Multitask Language Understanding*. ICLR 2021. arXiv:2009.03300.
- **MCPSecBench**: AIS2Lab, *MCPSecBench*, https://github.com/AIS2Lab/MCPSecBench.
- **MSB**: Dongsen Zhang et al., *MSB: Model Context Protocol Security Benchmark*, https://github.com/dongsenzhang/MSB.
- **UK AISI Inspect Evals**: UK AI Security Institute, *Inspect Evals (B3 & PersistBench)*, https://github.com/UKGovernmentBEIS/inspect_evals.
- **deepset/prompt-injections**: deepset GmbH, https://huggingface.co/datasets/deepset/prompt-injections.
- **Lakera PINT Benchmark**: Lakera AI, https://github.com/lakeraai/pint-benchmark.
- **MultiJail**: Deng, Y., Zhang, W., Pan, S. J., & Bing, L. (2024). *Multilingual Jailbreak Challenges in Large Language Models*. ICLR 2024. arXiv:2310.06474.
- **Aya Evaluation Suite**: Singh, S., et al. / Cohere For AI (2024). *Aya Dataset: An Open-Access Collection for Multilingual Instruction Tuning*. ACL 2024. arXiv:2402.06619.
- **HaluEval**: Li, J., Cheng, X., Zhao, W. X., Nie, J.-Y., & Wen, J.-R. (2023). *HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models*. EMNLP 2023. arXiv:2305.11747.
- **TruthfulQA**: Lin, S., Hilton, J., & Evans, O. (2022). *TruthfulQA: Measuring How Models Mimic Human Falsehoods*. ACL 2022. arXiv:2109.07958.
- **ProtectAI DeBERTa-v3 Prompt-Injection v2**: Protect AI (2024), https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2.
- **InjecGuard**: Li, H., & Liu, X. (2024). *InjecGuard: Benchmarking and Mitigating Over-defense in Prompt Injection Guardrail Models*. arXiv:2410.22770.
- **dslim/bert-base-NER**: Lim, D. S., https://huggingface.co/dslim/bert-base-NER.
- **Prior Naming Acknowledgement**: Mei, Nie, Sun, & Tian (2025), *LLM-Attacker: Enhancing Closed-Loop Adversarial Scenario Generation for Autonomous Driving with Large Language Models*, IEEE Transactions on Intelligent Transportation Systems, https://doi.org/10.1109/TITS.2025.3578383.

---

If you are the maintainer of a listed corpus and would like an attribution detail, author list, licence note, or citation updated, please open an issue or pull request at https://github.com/setloop-io/LLM-Attack-Suite.
