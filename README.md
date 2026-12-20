<div align="center">

# TuneSmith 🔨

**A local workbench for deciding whether to fine-tune, comparing model changes, and handing off a specific model with its evidence.**

Designed for small teams and individual practitioners: confirm what inputs are available, compare the current process on fixed development cases, and record whether to keep it, run a small training trial, or collect more evidence. When training is worthwhile, review regressions, independently test the chosen model, and carry verified corrections into a new data version. Optional BYOK analysis and local training support the workflow. [Product goals](docs/plans/north-star.md) · [Agent setup](docs/agent-setup.md) · [Validation records](docs/validation/)

* formerly "4-bit QLoRA Post-Training Framework"

[![Live Dashboard](https://img.shields.io/badge/LIVE-DASHBOARD-brightgreen?style=for-the-badge&logo=vercel)](https://benluo.art/qlora-dashboard/)
[![GitHub stars](https://img.shields.io/github/stars/Bensonluo/TuneSmith?style=for-the-badge)](https://github.com/Bensonluo/TuneSmith/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Transformers-yellow)](https://huggingface.co/)
[![Qwen3](https://img.shields.io/badge/Qwen3-0.6B--14B-6D4AAE)](https://github.com/QwenLM/Qwen)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)](https://streamlit.io/)

<img src="docs/assets/dashboard.gif" alt="Zero-key demo journey in the real UI: built-in demo task → basic analysis → contrast pairing check → sample confirm → full-data validation → blind label verification → train/val/test partitions → tokenizer preflight passed" width="80%">

*Zero-key demo journey, auto-recorded from the real dashboard — the built-in **fictional** after-sales-ticket task passing every semantic-safety gate with **no API key**. [Recording Guide](#how-the-hero-gif-was-captured--and-how-to-regenerate-it) explains how it was captured and how to regenerate.*

</div>

---

## 📌 Table of Contents

- [Why This Project](#-why-this-project)
- [Key Highlights](#-key-highlights)
- [Goal & Data Workflow](#-goal--data-workflow)
- [Supported Models & Hardware](#-supported-models--hardware)
- [Quick Start](#-quick-start)
- [Data Wizard (Guided Data Preparation)](#-data-wizard-guided-data-preparation)
- [Distributed Training (FSDP / DeepSpeed)](#-distributed-training-fsdp--deepspeed)
- [Model Registry (Lifecycle & Lineage)](#-model-registry-lifecycle--lineage)
- [Dashboard Tour](#-dashboard-tour)
- [Domain Adaptation](#-domain-adaptation)
- [Project Structure](#-project-structure)
- [中文说明](#-中文说明)

---

## 💡 Why This Project

A business team needs to know whether a new model improves on its existing process, whether its inputs are available at decision time, and which errors still need human review. TuneSmith connects those decisions with data preparation, local training, model evaluation and evidence for handoff.

The primary users are small business teams and individual practitioners with limited algorithm-engineering capacity. Agent-assisted diagnosis and real row previews support their decisions; local training, experiment tracking and model management support execution.

## ✨ Key Highlights

| Stage | Current capability | Engineering purpose |
|---|---|---|
| Goal and data intake | BYOK analysis, task inference, multi-source composition, real before/after previews | Turn business requirements into inspectable training examples |
| Semantic safety | Contrast pairing, blind label verification, learnability probe, scenario regression matrix | Catch incorrect supervision before spending training resources |
| Controlled preparation | Docker/Seatbelt-isolated adapters, grouped partitions, tokenizer preflight | Bound generated-code execution and detect leakage/truncated answers |
| Training and lineage | CUDA/MPS/CPU, SFT/DPO/GRPO/domain adaptation, FSDP/DeepSpeed/DDP, MLflow Registry | Connect training configuration, artifacts and model versions |
| Existing-process decision | Import current-process predictions on fixed development cases; compare errors and workload cost | Decide whether to keep the current process, try training or collect evidence |
| Comparable iteration | Frozen dev/test suites, base/parent/round comparison, regressions and human-reviewed corrections | Record why to adopt, iterate, stop or request more evidence |
| Acceptance and handoff | Group-aware final acceptance, HF/GGUF export and GGUF same-case artifact recheck | Keep the candidate decision, final result and exported artifact evidence distinct |

The goal-and-data loop currently connects local SFT/LoRA training; DPO/GRPO are available in the platform foundation and their integration into this same workflow remains on the roadmap. The hosted instance uses the same frontend in read-only display mode; run locally to execute the full Goal & Data workflow.

---

<a id="-goal--data-workflow-agent-assisted"></a>
## 🎯 Goal & Data Workflow

Describe a business goal and upload sample data (CSV / Excel / JSONL). Start with keyless basic analysis, or optionally configure a BYOK analysis agent using GLM Coding Plan, GLM API, a local service or an OpenAI-compatible endpoint. Review the actual input and answer previews and confirm the information available at the prediction moment:

```text
goal + samples → confirm available inputs → keyless or Agent-assisted analysis → verify supervision
  → grouped train/dev/test partitions → compare the current process on fixed development cases
  → record a decision: keep the current process / run a small trial / collect evidence
  → if training: tokenizer preflight → local training → inspect changes and regressions
  → record a development decision → independent final acceptance → model and evidence handoff
  → try the model → review human corrections → new data version with fixed cases preserved
```

Use **任务总览** to resume, **目标与数据** for the task and its decisions, **评测证据** and **模型对照** for saved reports, and **模型试用** to try the trained model and propose corrections. The core task services also have CLI entry points in `scripts/data_intake.py`.

**Design properties:**

| Property | What it means |
|---|---|
| Semantic safety layer (task-agnostic) | 盲标核验 hides existing answers and asks you to label samples yourself; 对比核验 makes you pair answers to the right inputs instead of nodding through a preview; a learnability probe supplies optional evidence about the task before training. Contrast and blind-label verification enforce their respective confirmation gates; the probe informs the user’s judgment |
| Scenario matrix regression | A growing matrix of input scenarios (GBK encodings, wide tables, mixed types, punctuation variants, …) runs as honest regression — each scenario records expected-vs-actual so coverage claims stay checkable |
| Business confirmation, not code review | Users validate meaning through real transformation previews (raw row → model input → answer); agent-drafted long-tail adapter code is verified against business cases **and counterexamples** before use, never executed unreviewed on real data |
| Real isolation for long-tail code | Adapter / custom-scoring code runs only inside Docker (`--network=none`, read-only, `--cap-drop=ALL`, non-root, pids/memory limits) or macOS Seatbelt (deny-by-default profile); no host fallback — an unavailable backend returns `unavailable`, not a silent bypass |
| Content-hash identity | Base weights, data versions, and eval protocols are identified by SHA-256 of actual content; a changed file invalidates stale confirmations and cached comparisons instead of reusing them |
| Frozen evaluation suites | Dev and final-test questions are frozen per round; new data can extend training but never rewrites the scored denominator, so round-over-round deltas stay comparable |
| One authorized OOM recovery | A single technical retry (smaller micro-batch + more grad accumulation, or gradient checkpointing) is tied to the same business round and recorded as such — no silent re-runs passed off as evidence |
| Honest evidence | Generation failures and truncations stay in the denominator; open-ended tasks stay "pending business review" instead of getting a fake accuracy; a round can conclude `insufficient_evidence` |

**Status (2026-12-20):** all 20 planned engineering tickets passed independent review. The offline non-slow regression recorded 4,530 passed and 3 skipped. Local synthetic checks included actual LoRA training, an independent acceptance result of insufficient evidence, reviewed correction revisions, and a GGUF runtime check whose output was truncated. Earlier Qwen3 and GLM records remain in [`docs/validation/`](docs/validation/). Real-user pilot results and business benefit remain unverified. [Acceptance details](docs/plans/acceptance.md#independent-final-review).

📖 [North star & product goals](docs/plans/north-star.md) · [Agent setup (BYOK)](docs/agent-setup.md) · [Long-tail adapters & sandbox](docs/agent-adapters.md) · [Business evaluation & bad-case evidence](docs/business-evaluation.md)

---

## 🖥️ Supported Models & Hardware

### Model Compatibility

| Model | NVIDIA VRAM (4-bit) | Apple Silicon 64GB (bf16) |
|-------|---------------------|---------------------------|
| Qwen3 0.6B | ~1.2 GB | ~1 GB |
| Qwen3 1.7B | ~2.0 GB | ~2 GB |
| Qwen3 4B | ~3.5 GB | ~4 GB |
| Qwen3 8B | ~6.0 GB | ~8 GB |
| Qwen3 14B | ⚠️ Needs 16GB+ | ~14 GB |
| Llama 3.2 1B | ~1.8 GB | ~2 GB |
| Llama 3.2 3B | ~4.5 GB | ~6 GB |
| Qwen 0.5B / 1.5B | ~1.5 / ~2.3 GB | ~1 / ~3 GB |

### Hardware Requirements (any one)

- 🖥️ **NVIDIA GPU** — 8GB+ VRAM (RTX 4060 / 3060 / 4070 sufficient for ≤4B models)
- 🍎 **Apple Silicon** — 16GB+ unified memory (M1/M2/M3/M4 Pro/Max/Ultra)
- 💻 **CPU** — for testing/validation only (not recommended for real training)

---

## 🚀 Quick Start

### Option 1: Dashboard (recommended)

```bash
git clone https://github.com/Bensonluo/TuneSmith.git
cd TuneSmith

python -m venv venv && source venv/bin/activate
pip install -e ".[ui]"        # Installs MLflow + Streamlit + Plotly

# Launch MLflow + Streamlit dashboard
python scripts/launch_dashboard.py
```

Open http://localhost:8501. The dashboard lands on **任务总览**, which lists your
tasks with their next action and recorded evidence; start a new task there or
open **目标与数据** directly. Describe the business goal and upload sample data.
Use keyless basic analysis or configure the optional Agent, then review the
available inputs and transformed examples. Provide full data and confirm the
training partitions, compare the existing process, and record a first decision. The same
page supports local model training, baseline/adapter comparison, correction
review and evidence-based next-step advice. Returning later, reopen **任务总览** to
continue the same task or review a new correction batch on **目标与数据**; use
**模型试用** to try an exported model, and read the delivery handoff to keep the
development decision, independent acceptance and exported-artifact check
separate. See [Agent setup and workflow](docs/agent-setup.md).

**First time / no API key?** Expand 「第一次使用？用内置演示任务开始」 on the
new-task screen — one click creates a fictional after-sales-ticket task whose
every step (basic analysis, preview confirmation, contrast check, blind label
verification) is identical to a real task, reaching the pre-training checks with
no API key at all. To continue to actual fine-tuning, prepare a local base model
first (0.6B has the smallest disk footprint):

```bash
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```

In China, run `export HF_ENDPOINT=https://hf-mirror.com` first (if downloads still
fail with the mirror set, try `https://huggingface.co` once — some networks redirect
the mirror to the official hub). Models downloaded
to `models/` are auto-discovered in the 「本机已准备的候选模型」 list — see
[Agent setup and workflow](docs/agent-setup.md) for the full local-model guide.

This workflow is under active development. Local execution has been verified on
fictional data, including a second improvement round and a separate final
acceptance workflow. Real customer acceptance and demonstrated business benefit
remain open. Existing Training Lab presets are also available for prepared datasets.

### Option 2: Try the Live Dashboard

Don't want to install? **[Try the dashboard online →](https://benluo.art/qlora-dashboard/)**

The hosted instance runs the **same Streamlit frontend** (`ui/app.py`) in **read-only display mode**, including 🧩 **Goal & Data**. Browse the built-in example preview and recorded local validation results. The cloud instance has no GPU and does not execute training, model inference, uploads or external Agent calls. Run it locally with Option 1 for the full workflow. Deployment instructions: [Cloud display](deploy/README.md).

### Option 3: CLI training

```bash
# Quick validation run (5–10 min)
python scripts/train_quick_test.py

# Medical entity domain training
python scripts/train_medical_entity.py --poc    # 8GB NVIDIA GPU
python scripts/train_medical_entity.py --mac    # Apple Silicon
python scripts/train_medical_entity.py          # 24GB GPU (full)

# Custom dataset SFT
python scripts/train_sft.py --dataset data/custom/my_data.jsonl

# DPO preference optimization
python scripts/train_dpo.py --quick-test

# Master data matching (institution + product, messages format)
python domains/master_data/scripts/train.py --mac-35-4b
```

> 💡 **In China?** Set HF mirror to avoid download timeouts:
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```
> Already set and still failing? Try the official hub once
> (`export HF_ENDPOINT=https://huggingface.co`) — on some networks the mirror
> redirects file requests to the official hub and the download library cannot follow.

### CLI Commands

After an editable install (`pip install -e ".[dev]"`), all ten console commands below are available on your PATH:

| Command | Description |
|---------|-------------|
| `train-sft` | Supervised Fine-Tuning (SFT) with QLoRA |
| `train-domain` | Domain-adaptation training (built-in: medical entity matching) |
| `train-dpo` | DPO preference training on chosen/rejected pairs |
| `train-grpo` | GRPO training with pluggable reward functions |
| `merge-lora` | Merge a trained LoRA adapter into the base model |
| `evaluate-model` | Evaluate fine-tuned models (perplexity, generation, comparison) |
| `eval-harness` | Benchmark on public tasks via lm-evaluation-harness (`.[eval]` extra) |
| `run-flywheel` | Run one iteration of the self-improving data flywheel |
| `download-data` | Download and prepare datasets from Hugging Face or local sources |
| `qlora-dashboard` | Launch the MLflow + Streamlit dashboard |

---

## 🧙 Data Wizard (Guided Data Preparation)

Most fine-tuning projects die at step zero: turning a raw spreadsheet into a training set. The Data Wizard walks a non-ML engineer through it — import a CSV/Excel/JSONL of `alias → standard name` rows, and it handles candidate sampling, difficulty stratification, dedup, splitting, and quality checks:

```bash
# Step 1: see what the wizard would do (no files written)
python scripts/data_wizard.py --input data/raw/drugs.csv --suggest

# Step 2: generate train/val/test + quality report
python scripts/data_wizard.py --input data/raw/drugs.xlsx --out-dir outputs/wizard/drugs

# Override the auto-detected column mapping if needed
python scripts/data_wizard.py --input drugs.csv \
    --standard-col 标准名 --query-col 别名 --code-col 编码

# Typo-robustness copies (corrupted query + unchanged answer, one per sample)
python scripts/data_wizard.py --input drugs.csv --noise-augment
```

**Built-in guardrails** (the expert judgment is baked in, not required from you):

| Stage | What it does | Why it matters |
|-------|--------------|----------------|
| Column mapping | Auto-suggests which column is the alias / standard name / code | H2O LLM Studio-style import UX |
| Candidate sampling | Builds multiple-choice lists with prefix hard-negatives, **randomly shuffled** | Prevents position-bias shortcut learning |
| Entity-group split | All variants of one entity stay in the same split | Kills train/test leakage — the #1 silent metric killer |
| 数据体检 (health checks) | 7 gates: leakage, ambiguous aliases (one query → multiple standards), duplicates, position bias, candidate counts, dropped rows, difficulty balance | Errors block export; warnings explain the risk + fix in plain language |
| Difficulty stratification | easy / medium / hard by edit distance | Enables stratified evaluation later |
| Noise augmentation (opt-in) | `--noise-augment` appends a typo-corrupted copy of every query (adjacent swap / dropped / doubled char); labels & candidates unchanged, difficulty re-scored | Real users typo — the model learns "typos don't change the match"; val/test get perturbed views free |

Output: `train.json` / `val.json` / `test.json` in Alpaca format (drop-in compatible with `train-domain` and `MedicalEntityDataset`) plus a `wizard_report.json` with every check result. Exit code 0 = safe to train, 2 = fix first.

New verticals plug in via `register_template()` — the medical entity template is the reference implementation.

---

## 🌐 Distributed Training (FSDP / DeepSpeed)

Scale from a single GPU to multi-GPU with **zero training-loop changes**, using the **industry-standard 2026 stack**: FSDP (PyTorch-native) in bf16 full precision, with DeepSpeed for scale-beyond.

### One-liner launches

```bash
# FSDP — the PyTorch-native DEFAULT for multi-GPU LLM training (what Meta uses for Llama)
./scripts/launch/train_fsdp.sh 4 Qwen/Qwen3-1.7B

# DDP — plain replication, the simple baseline
./scripts/launch/train_ddp.sh 4 Qwen/Qwen3-1.7B

# DeepSpeed ZeRO-3 + offload — extreme scale (70B+, CPU/NVMe offload)
torchrun --nproc_per_node=8 scripts/train_sft_distributed.py \
    --model-name Qwen/Qwen3-72B --distributed-preset zero_stage_3_offload --quantization-bits 0
```

### Strategy at a glance

| Strategy | Shards | When to use |
|----------|--------|-------------|
| **FSDP full_shard** ⭐ | params + grads + optimizer | **DEFAULT** — standard multi-GPU, PyTorch-native |
| FSDP sharded_grad_scaled | grads + optimizer only | Lighter sharding (≈ ZeRO-2) |
| DDP | Nothing (full copy/GPU) | Simple baseline; model fits on one GPU |
| DeepSpeed ZeRO-2 | optimizer + gradients | Same idea as FSDP, via DeepSpeed |
| DeepSpeed ZeRO-3 + offload | everything (+ CPU/NVMe) | Extreme scale beyond FSDP |

> **2026 practice**: run FSDP in **bf16 full precision** (`--quantization-bits 0`). Full-parameter sharding (FSDP full_shard / ZeRO-3) is the standard; QLoRA is reserved for genuinely memory-tight single-GPU scenarios. The launcher warns if you combine full sharding with 4-bit quantization.

### Benchmark it

```bash
./scripts/launch/benchmark_distributed.sh Qwen/Qwen3-1.7B 4
```

Runs single-GPU → DDP → FSDP → ZeRO-2 → ZeRO-3 and logs throughput + memory. Paste (sanitized) results into [`benchmark/README.md`](benchmark/README.md).

📖 **Full guide**: [`docs/distributed_training_guide.md`](docs/distributed_training_guide.md) — FSDP vs DeepSpeed, strategy selection, QLoRA caveats, multi-node setup, troubleshooting.

---

## 🗂️ Model Registry (Lifecycle & Lineage)

Close the loop after fine-tuning: **merge → register → stage → trace**. Every registered model version links back to the exact training run that produced it (params + metrics), so you always know which model is in Production and why.

### Automatic registration

Flip two config flags and the trainer does the rest:

```python
LoggingConfig(
    use_mlflow=True,                # tracking must be on
    register_model=True,            # 🆕 auto-register after training
    registry_model_name="Qwen3-1.7B-QLoRA",
    merge_before_register=True,     # merge LoRA into base before logging
    registry_stage="Staging",
)
```

After `save_model()`, the trainer automatically: (1) merges the adapter into the base, (2) logs the merged model to MLflow, (3) registers it as a new version, (4) stages it. Registration failures never fail the training run.

No YAML editing needed — the dashboard's **Training Lab → Registry** section sets the same flags with two clicks (SFT & DPO; the UI hides it for GRPO, whose trainer has no registration hook).

### Manual registration (no retraining)

```bash
# Merge a previously-trained adapter
python scripts/merge_adapter.py \
    --adapter-dir outputs/sft/run-xxx \
    --output-dir outputs/merged/run-xxx

# Register it
python scripts/registry_cli.py register \
    --model-dir outputs/merged/run-xxx \
    --name Qwen3-1.7B-QLoRA
```

### Manage the lifecycle

```bash
# List all versions + stages
python scripts/registry_cli.py list

# Promote to Production
python scripts/registry_cli.py transition \
    --model-name Qwen3-1.7B-QLoRA --version 3 --stage Production

# Trace a version back to its training (params + metrics)
python scripts/registry_cli.py info \
    --model-name Qwen3-1.7B-QLoRA --version 3
```

📖 **Full guide**: [`docs/model_registry_guide.md`](docs/model_registry_guide.md) — lifecycle, lineage, troubleshooting. Includes 3 tracking bug fixes (DPO callback mount, double-write removal, lineage link).

---

## 📊 Dashboard Tour

Ten pages cover the workflow from a business goal through trying the result. The sidebar groups them into 业务任务 / 训练与证据 / 模型管理 / 数据工具:

| Page | What you do there |
|------|-------------------|
| 🗂️ **任务总览 (Task overview)** | Landing page — your tasks with their next action and recorded evidence; open a task to continue where it stopped |
| 🎯 **目标与数据 (Goal & Data)** | Analyze samples without a key or with the optional Agent, compare the current process, record decisions, train and evaluate candidates, review corrections, and inspect acceptance and handoff evidence |
| 🧪 **训练实验室 (Training Lab)** | Pick preset (⚡ Quick / 🔥 Standard / 🚀 Full) → configure hyperparams → launch → watch live loss curves; dataset pre-filled automatically when sent from Data Wizard; submit-time **dataset preflight** blocks nonexistent paths / wrong formats (with a fix suggestion) before a single GPU-minute is wasted; a 🔍 **preview station** inspects any local dataset on demand (format + record count + first 3 samples) — no submit needed; finished runs show a 🧭 **next-steps panel** with a **one-click merge** button (adapter → standalone model in `outputs/merged/`, idempotent — already-merged runs show a ✅ and link straight to 模型试用) plus evaluate/register commands instead of a dead-end ✅ |
| 📈 **实验记录 (Experiments)** | Browse all MLflow runs, filter by status/model, compare params, view metric diffs |
| 🎯 **评测证据 (Evaluation)** | Reopen task-bound development reports or browse domain-specific charts, scores and historical evidence |
| ⚖️ **模型对照 (Model Comparison)** | Inspect compatible task reports, paired regressions and corrections, alongside domain comparisons and cost estimates |
| 🗃️ **模型与版本 (Model Registry)** | Registered versions with lineage, champion/challenger aliases, legacy stage transitions |
| 🧙 **数据向导 (Data Wizard)** | Upload CSV/Excel/JSONL → confirm column mapping → one-click training-set generation with 7 quality checks (see above) → **send to Training Lab without touching a terminal** |
| 💬 **模型试用 (Chat)** | Talk to any training artifact — pick an adapter from `outputs/` (base model auto-read from `adapter_config.json`) or a merged model / any base, load it in-process (adapter merged on the fly), and chat with **token-by-token streaming**; system prompt, temperature, thinking-mode controls included |
| 📚 **示例与历史 (Examples & history)** | Read-only public experiment archive — how sample data enters the model, what happened during training, and whether the exported model answers the same way; needs no local model or MLflow |

```bash
pip install -e ".[ui]"
streamlit run ui/app.py
```

When upgrading an existing Git checkout, stop Streamlit and check for a leftover
`ui/pages/` directory. Move any custom files elsewhere, then remove generated
bytecode caches and the retired directory before restarting. Streamlit detects
even an empty `pages` directory as legacy navigation; current scripts live in
`ui/views/`. Fresh checkouts do not need this migration.

---

## 🏥 Domain Adaptation

Domains are self-contained modules under `domains/`:

```
domains/medical_entity/
├── prepare_data.py    # Dataset preparation
├── evaluate.py        # Domain-specific evaluation
├── data/              # Train/val/test splits
└── eval/              # Custom eval logic + reports
```

### Built-in: Chinese Medical Entity Matching

Fine-tune Qwen3 to normalize drug names and hospital names — with **difficulty-stratified evaluation** (easy/medium/hard) and entity-type breakdown (drug, hospital, etc.).

### Adding your own domain

1. Add a dataset class in `src/data/`
2. Add config in `config/domains/`
3. Create `domains/your_domain/` with `prepare_data.py`, `evaluate.py`, `data/`
4. Register a chart adapter in `ui/components/domain_adapters.py`

---

## 📁 Project Structure

```
TuneSmith/
├── config/                 # Configs + presets + model registry
│   ├── base.py             # Model / training / LoRA / logging configs
│   ├── sft.py  dpo.py  grpo.py   # Technique-specific configs
│   ├── models.yaml         # VRAM table + LoRA target modules
│   └── domains/            # Domain training presets
├── src/
│   ├── agent/              # BYOK analysis agent (providers, intake/training/eval/revision flows)
│   ├── workbench/          # Goal→data→training→evaluation→iteration services (business evaluation, sandbox, acceptance, …)
│   ├── models/             # Loading, quantization, merging
│   ├── data/               # Alpaca / Finance / Medical / DPO loaders + data wizard
│   ├── data_flywheel/      # Bad-case mining / synthesis pipeline + dataset registry
│   ├── training/           # SFT + Domain + DPO + GRPO trainers + callbacks
│   ├── evaluation/         # Metrics, generation, comparison
│   ├── inference/          # Chat model discovery + streaming engine
│   ├── tracking/           # MLflow integration + runner + registry
│   └── utils/              # Platform detection, logging, memory
├── ui/                     # Streamlit dashboard
│   ├── app.py              # Entry point
│   ├── components/         # Reusable charts, filters, adapters
│   ├── components/        # incl. workspace.py (task overview) + shell
│   └── views/              # 8 explicitly registered view scripts
├── domains/                # Self-contained domain modules
├── scripts/                # CLI entry points (train/eval/merge)
├── notebooks/              # Educational Jupyter notebooks
├── docs/                   # Theory + tutorials
└── tests/                  # Unit + integration tests
```

---

## 🛠️ Configuration Examples

### Training Presets

```python
# config/domains/medical_entity.py — one preset per hardware target
MEDICAL_ENTITY_MAC_1B_CONFIG = SFTConfig(
    model=ModelConfig(
        name="Qwen/Qwen3-1.7B",
        quantization_bits=None,        # bf16 on Apple Silicon (QLoRA is CUDA-only)
        max_length=512,
        torch_dtype="bfloat16",
    ),
    lora=LoRAConfig(r=16, lora_alpha=32, ...),
    ...
)
```

Presets: `mac` (Qwen3-14B), `mac-8b`, `mac-2b` (Qwen3.5-2B), `mac-1b` (fastest),
`mac-35-4b`, `mac-small`, `poc` (4-bit, 8GB NVIDIA), `full` — selected by the
matching `train-domain` flag. The dashboard's Training Lab presets (⚡ Quick /
🔥 Standard / 🚀 Full) are set in the page, not in `config/sft.py`.

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `HF_ENDPOINT` | Hugging Face mirror (China) | `https://huggingface.co` |
| `CUDA_VISIBLE_DEVICES` | GPU selection | `0` |
| `MLFLOW_TRACKING_URI` | MLflow server | `file:./outputs/mlruns` |

---

## 🐛 Troubleshooting

<details>
<summary><b>Common issues</b></summary>

**Out of memory on 8GB VRAM**
```bash
python scripts/train_medical_entity.py --poc  # Uses Qwen3-4B with reduced seq length
```

**Model downloads stuck (China)**
```bash
export HF_ENDPOINT=https://hf-mirror.com
# Still failing with a `LocalEntryNotFoundError` in the log? Try the official hub once:
export HF_ENDPOINT=https://huggingface.co
```

**Apple Silicon slower than expected**
- Check Activity Monitor → GPU History
- Ensure MPS is available: `python -c "import torch; print(torch.backends.mps.is_available())"`
- Use bf16 (default); fp32 will be ~3× slower

**MLflow UI not loading**
```bash
pip install mlflow
python scripts/launch_dashboard.py  # Starts both MLflow + Streamlit
```

</details>

---

## 🗺️ Roadmap

The [90-day product roadmap](docs/plans/roadmap.md) focuses on verifying inputs, comparing the current process before training, reviewing regressions and testing real adoption. See the [development queue](docs/plans/development-plan.md), [independent acceptance checklist](docs/plans/acceptance.md) and [pilot worksheet](docs/plans/pilot.md). The checkmarks below track engineering coverage. External validation is tracked separately.

**Core line — from business goal to verified fine-tuning** ([north star](docs/plans/north-star.md)):

- [x] P0 · Goal + sample analysis: joint diagnosis, clarifying questions, data recipe with real previews
- [x] P1 · Data pipeline: multi-source composition, sandboxed long-tail adapters, full-data validation, grouped partitions, tokenizer preflight
- [x] P2 · First training round: agent-recommended plans, local training, baseline/adapter comparison on the same dev set, one authorized OOM recovery
- [x] P3 · Second round & acceptance: bad-case evidence, frozen eval suites, hypothesis-driven data revision, base/parent/round comparison, adopt-iterate-stop decisions, final acceptance on held-out test
- [ ] P0–P3 on real customer tasks (all stages above are technically verified end-to-end on fictional data; real business acceptance is the open milestone)
- [ ] P4 · On demand: DPO/GRPO through the same goal→data loop, external API models in comparisons, and broader validation of the [existing time-based splits](docs/business-evaluation.md) on real forecasting tasks

**Platform foundation (shipped):**

- [x] Cross-platform training (NVIDIA / Apple Silicon / CPU)
- [x] Semantic safety layer: blind label verification, contrast checks, learnability probe, scenario matrix regression
- [x] SFT + DPO + GRPO + Domain Adaptation
- [x] Streamlit dashboard (10 pages) + MLflow tracking + Model Registry
- [x] Distributed training (FSDP / DeepSpeed / DDP)
- [x] Medical entity + master data domain showcases
- [x] Difficulty-stratified evaluation

---

## 🤝 Contributing

Contributions are welcome — especially:
- 🎯 New domain adapters (legal, finance, code, etc.)
- 🍎 Apple Silicon performance optimizations
- 📊 New evaluation metrics or visualizations
- 🐛 Bug fixes with a failing test

---

## 📜 License

[MIT](LICENSE) — free for personal and commercial use.

If this project helped you fine-tune on budget hardware, please ⭐ star the repo.

---

## 📬 Contact

- 💼 **Portfolio**: [benluo.art](https://benluo.art)
- 🐙 **GitHub**: [@Bensonluo](https://github.com/Bensonluo)
- 💬 **Issues**: [GitHub Issues](https://github.com/Bensonluo/TuneSmith/issues)

---

## 🇨🇳 中文说明

**面向小团队与个人使用者的本地微调决策工作台** — 从业务目标和样例数据出发，确认预测时可用的输入，以零密钥基础分析或可选的 BYOK Agent 检查数据和监督语义；在固定开发题上比较现有流程，决定继续现有流程、尝试训练还是补充证据。需要训练时，可进行本地微调、查看退步与改进、独立验收，并将人工纠正审阅后纳入新数据版本。

> 当前状态：计划内 20 项工程任务已通过独立验收；离线非慢速回归 4,530 通过、3 跳过。合成数据演练覆盖真实 LoRA 训练、独立验收、纠正回流及 GGUF 运行核验，其中 GGUF 输出发生截断并如实记录。真实用户试点和业务收益仍待验证。详见[验收报告](docs/plans/acceptance.md#independent-final-review)。

### 核心亮点

- **目标与数据主线**：目标 + 样例 → 零密钥或 Agent 分析 → 核验监督与分区 → 比较现有流程并记录决定 → 按需训练、对照、验收与交接
- **人工纠正与交付证据**：人工填写的纠正先核查冲突和保留题集，再审批生成新数据版本；开发决定、独立验收和 GGUF 导出产物同题核验分别记录
- **语义安全层(与任务类型无关)**:盲标核验(隐藏答案让用户自己标)、对比核验(配对选择,防盲点头)、可学性探针(训练前提供可选证据)、确定性门禁——业务语义判断不静默通过;场景矩阵持续回归输入形态边界(编码、宽表、混合类型、标点变体等)
- **跨平台训练**:自动检测 NVIDIA GPU(4-bit QLoRA)/ Apple Silicon(bf16 MPS)/ CPU
- **四种后训练技术**:SFT(监督微调)、DPO(直接偏好优化)、GRPO(组相对策略优化,可插拔奖励)、领域适配
- **Streamlit 全生命周期面板**:目标与数据 → 配置训练 → 监控 → 评估 → 对比 → 对话,10 个页面
- **MLflow 实验追踪**:自动记录指标、参数对比、运行历史
- **领域适配系统**:内置医疗实体匹配示范(中文药品名/医院名归一化)
- **难度分层评测**:简单/中等/困难三档,带置信度校准
- **执行摘要自动生成**:Markdown 报告 + 成本估算 + 部署建议
- **Qwen3 全系列支持**:0.6B / 1.7B / 4B / 8B / 14B,LoRA r=16–64

### 快速开始

```bash
git clone https://github.com/Bensonluo/TuneSmith.git
cd TuneSmith
pip install -e ".[ui]"
# 国内网络 pip 安装慢（含 torch 大包）可加：
#   pip install -i https://mirrors.aliyun.com/pypi/simple/ -e ".[ui]"
python scripts/launch_dashboard.py
# 打开 http://localhost:8501
```

打开页面后先到「任务总览」(任务、下一步动作和已有证据都在这里),点「目标与数据」新建或继续任务:第一次使用可展开「第一次使用？用内置演示任务开始」一键创建虚构售后工单任务,全程不需要任何 API 密钥就能走到训练前检查。之后再次打开先从「任务总览」回到原任务,或在「目标与数据」审阅新一批纠正并生成下一版数据;要继续走到微调训练,先准备一个本地基础模型(0.6B 磁盘占用最小):

```bash
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```

国内网络先执行 `export HF_ENDPOINT=https://hf-mirror.com`;已经设着镜像仍失败(日志里有 `LocalEntryNotFoundError`),就换成 `https://huggingface.co` 试一次。下载到 `models/` 后,「用当前数据微调模型」区的「本机已准备的候选模型」会自动发现它;准备本地模型的完整说明见 [Agent setup and workflow](docs/agent-setup.md)。

### 显存参考

| 模型 | NVIDIA 4-bit | Apple Silicon 64GB |
|------|-------------|--------------------|
| Qwen3-0.6B | ~1.2 GB | ~1 GB |
| Qwen3-1.7B | ~2.0 GB | ~2 GB |
| Qwen3-4B | ~3.5 GB | ~4 GB |
| Qwen3-8B | ~6.0 GB | ~8 GB |
| Qwen3-14B | 需 16GB+ | ~14 GB |

> 💡 国内用户加镜像:`export HF_ENDPOINT=https://hf-mirror.com`;设了仍失败就换 `https://huggingface.co` 试一次(有的网络下镜像站会整站跳转)。

---

<details>
<summary>🎬 Demo Recording Guide (for maintainers)</summary>

### How the hero GIF was captured — and how to regenerate it

The current `docs/assets/dashboard.gif` was **auto-recorded from the real UI** (nothing staged): launch the dashboard locally, expand 「第一次使用？用内置演示任务开始」, create the built-in demo task, then drive the whole zero-key journey — basic analysis, contrast pairing check (two consecutive correct rounds), sample confirm, built-in demo full-data validation, blind label verification (5/5), partition materialization (train 8 / val 1 / test 1), and the tokenizer preflight with a locally cached model. One viewport screenshot per step is kept in `docs/assets/frames/` (01-entry … 11-preflight-passed); Pillow re-assembles them into the GIF.

To regenerate after UI changes: re-capture the frames, re-run the assembly, and keep two invariants — the result stays **under 5MB**, and the hero caption stays honest about what the clip actually shows (fictional data, zero key).

</details>
