# Independent acceptance checklist

[Roadmap](roadmap.md) · [Ticket queue](development-plan.md) · [Receipts](receipts.md) · [Pilot worksheet](pilot.md)

Historical validation records use redacted local home and temporary-directory prefixes. Their recorded metrics and original artifact digests are retained; any digest that covers an original path refers to the pre-redaction evidence.

**Status** — A1–D3 (20/20) accepted after independent engineering review and corrections. Actual synthetic local training and GGUF runtime outcomes were observed. Real human pilot validation remains pending. See the [independent final review](#independent-final-review) and [ticket receipts](receipts.md).

## Baseline and handoff

The product review used local revision `929fc4f`. In a six-file targeted run, 116 of 117 tests passed. The open-response journey failed at the tiny GPT-2 positional embedding. The original case failed again and both single-variable controls passed. [A4](delivery/01-inputs.md#a4) documents this issue. These historical counts are not targets for later builds. Record the new test inventory, new failures, fixes, skips and the actual reviewed revision.

The final reviewer should start from the current working tree and the [receipts](receipts.md). Check the diff against the recorded starting point, preserving independent user edits. Look for weakened assertions, skipped paths, hidden defaults, silent score inflation and duplicate state. Each high-impact case below needs both expected behavior and direct observed evidence.

## Product-level acceptance cases

| Check | Tickets | Independent exercise | Required observation |
|---|---|---|---|
| V01 | A1–A3 | Run the [late-field fixture](delivery/01-inputs.md#fixture) via custom upload and service calls. Rename the suspect column. Try a legitimate post-closure task. | Unconfirmed late inputs cannot silently pass. Excluding the field exposes eight conflicts. A confirmed legitimate use remains possible. |
| V02 | A2–A3 | Change the mapping after pairing, then submit from an old tab and attempt a direct launch. Reopen an old snapshot and all three demos. | Stale authorization fails, history is readable, normal zero-key paths still work. |
| V03 | A4 | Prepare capacity/request pairs of 64/256, 64/64 and 256/256. Test manual and recommended execution and a stale prepared run. | Known overflow stops before the worker. Valid open-response training still produces a real adapter and manifest. |
| V04 | A5–A6 | Return to one real task at both screen sizes. Repeat with empty, unreadable and read-only states. Refresh, exit and explicitly resume; revisit after revision and replay concurrent store writes. | First-screen resume, correct task, no duplicate or false return events, no business content in the optional event export. |
| V05 | B1–B3 | Export frozen development inputs using train/test sentinels. Reorder predictions, omit one, return a blank answer, duplicate one, substitute a foreign ID and change a scorer. Try a final-test report and select a specific candidate. | No protected values escape. Invalid identities cannot replace a valid result. Two right, one wrong and one missing score 2/4; blanks and omissions reconcile and final-test evidence is refused. |
| V06 | B4–B5 | Use an adequate current rule with no weights installed. Save a stop decision. Try a weak rule and choose a small trial. Reload and change input meaning. Try a score from another task, and reopen a decision containing a complete cost account. | The user can stop without compute. The trial follows normal approvals. Currency and time stay separate, missing data stays visible and the cited cost is recoverable. Old decisions are historical. |
| V07 | C1–C2 | Use two tasks with the same title. Move from the overview to both evidence pages, switch sources, corrupt one report and reload. | Full identity is preserved. A prior or domain record cannot certify this task. Public evidence stays read-only. |
| V08 | C3 | Replay 81 to 86 correct out of 100 with nine fixes and four regressions. Swap sides, change the protocol, include truncation and manual cases. | Regressions are inspectable. Counts reconcile, failures stay in scope and incomparable runs receive no unqualified gain. |
| V09 | C4 | Use eight successful test cases in two independent groups with a minimum of three. Repeat with unknown groups and old criteria. | Insufficient evidence when a required group threshold is unmet or unverifiable. No retroactive change to historical decisions or test exposure. |
| V10 | C5–C6 | Submit a clean corrected example, a repeated input, a shared held-out group and a stale double submission. | Only approved eligible data enters a new training version once. Earlier evidence, frozen cases and the original model remain intact. |
| V11 | D1–D2 | Inspect the selected adapter, an exported artifact and a different file at the same path. Exercise missing runtime and partial generation. | Version selection, final outcome and delivery verification remain distinct. No inherited score or silent success. |
| V12 | D3 | Reopen after restart and process a second independent batch. Inspect the branch that retained the current process. | Both decisions and their evidence remain recoverable. Synthetic replay and real adoption are reported separately. |

<a id="browser"></a>
## Browser checks

Use an isolated local test copy with synthetic fixtures and an empty output store. Reuse the project environment. Do not overwrite an existing user's workbench or run a deployment script. From the isolated root run the local entry point with an unused loopback port, for example:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 venv/bin/python -m streamlit run ui/app.py --server.address=127.0.0.1 --server.port=18672 --server.headless=true
```

Use a second local run with `TUNESMITH_DISPLAY_ONLY=1` to check the display boundary. Use the project interpreter's absolute path if the isolated copy does not include a virtual environment. Stop only the review instance afterwards.

- At 1440 × 900 and 390 × 844, capture initial and return states, the primary action position and the task reached. Check keyboard access and long task names.
- For forms, inspect the effective persisted value after rerender and navigation. A toast or changed widget alone does not establish that a launch or saved record used the value.
- Check the new-user, returning-user and public paths. Verify no unexpected worker, model download, agent call or write from view-only actions. Record errors with their visible effects and distinguish transient warnings.
- Keep independent evidence of screenshots, commands and test summaries free of customer data. Record scope and any untested browser behavior in the ledger.

<a id="regression"></a>
## Regression checks

Run each delivered card's named targets and its new tests. Re-run the original six groups on the integrated version from the repository root:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 venv/bin/python -m pytest -q --no-cov \
  tests/unit/test_product_journey.py tests/unit/test_scenario_matrix.py \
  tests/unit/test_funnel_report.py tests/unit/test_acceptance.py \
  tests/unit/test_iterations.py tests/unit/test_learnability_probe.py
```

Run the documentation contract and the full local non-slow unit suite before the final engineering verdict. Record the scope of slow-marked tests separately. Check any new scripts and environment requirements against the repository instructions before execution. No external paid-model calls or infrastructure changes are part of this review.

```sh
venv/bin/python -m pytest -q --no-cov tests/unit/test_readme_alignment.py
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 venv/bin/python -m pytest -q --no-cov --tb=short -m 'not slow' tests/unit
venv/bin/python -m ruff check .
venv/bin/python -m ruff format --check .
git diff --check
git status --short
```

If a run is interrupted report it as incomplete, including the last completed test group. Distinguish an unrelated baseline failure from a regression with a controlled reproduction. A missing runtime or participant is a pending evidence item. It does not turn a simulated result into a verified one.

## Implementation delivery package (historical, C1–D3)

The following is the implementation handoff prior to independent review. The later [verdict](#independent-final-review) supersedes its pending items where verified. The implementing evidence is recorded by ticket in the [receipt ledger](receipts.md#ticket-ledger-c1d3) and the D3 rehearsal receipt.

- **Engineering scope** — C1–C6 and D1–D3 are ready for review with focused tests and receipts. D3 adds the repeatable offline two-task rehearsal in `tests/unit/test_repeat_use_rehearsal.py`; the named D3 checks and the cross-phase regression are recorded in the receipt. Earlier A6/B5 validation records remain unchanged.
- **Runtime and devices** — D3 runs real service APIs, disk reopening, a tiny local tokenizer preflight, and an injected merger for export; it is not a real GPU training run or a business-quality test. D2's exact-artifact GGUF recheck has controlled-fixture evidence; a real-runtime check remains pending because the historical session is blocked by `dev_cases_unavailable` after its full-data revision changed, and historical evidence was not mutated. CUDA/Windows/multi-GPU training, external MLflow servers and Ollama/LM Studio runtimes were not exercised in this offline package and remain untested here.
- **Isolated browser evidence** — local isolated copy with synthetic fixtures and empty output store, 1440 × 900 and 390 × 844, plus a separate `TUNESMITH_DISPLAY_ONLY=1` run: empty overview, synthetic demo task creation, reload/reopen of the same task, `模型试用` load, and read-only browsing with unchanged files (402 files) and disabled write controls. Screenshots and JSON results are local evidence under `/tmp/tunesmith-d3-browser-evidence`; no deployment was performed. The D3 browser pass covers the repeat-use entry flow; C2 evaluation-page handoff, C3 comparison outcome view, C4 acceptance group control, C5 Chat proposals, C6 correction review/apply and D1/D2 handoff/recheck controls have AppTest coverage but no separate browser screenshot in this delivery, and are recorded as pending browser evidence in the D3 receipt.
- **Human pilot** — pending, zero participant results. `docs/plans/pilot.md` remains a template; the scripted repeat-use rehearsal is not a pilot row and cannot fill one.
- **Open limitations carried in receipts** — C3 severe-case severity is not persisted in stored reports; C4 group counts rely on group columns recorded at freeze time; C5/C6 raw append supports CSV/JSONL single-table recipes and requires fresh label re-verification after a new version; D1 old GGUF exports without `hf_tokenizer` remain readable but not check-capable; D2 implements the existing offline GGUF token-contract runtime path only and never inherits final acceptance.

## Final verdict

1. **Engineering** — mark each delivered ticket accepted, needs changes or unverified. Require a correction for unsafe launch, test contamination, incorrect evidence attribution, loss of user work or a serious regression. For each finding, record reproduction, impact, fix scope and retest. Retest the affected cards and preserve earlier findings.
2. **Runtime** — name the artifact type and runtime actually checked, the number of independent groups and cases, failures and limits. State explicitly if there is no real run.
3. **Product** — report the pilot counts from the worksheet. Review the original scope if users cannot make independent decisions or have no reason to return. Never mark market or business validation complete from unit tests, demos or rehearsal.


<a id="independent-final-review"></a>
## Independent final review — 2026-12-20

**Engineering verdict:** all 20 roadmap tickets A1–D3 accepted after independent corrections. The non-slow offline suite finished with **4,530 passed, 3 skipped, zero failures** (660.71 seconds). The [independent receipt](receipts.md#independent-final-receipt) records failure reproductions, fixes and scope. No publishing or deployment was performed.

### Product and strategy assessment

The 90-day direction remains coherent with the north star. A small team with a repeated, verifiable task and access to a business reviewer can progress from input availability and an incumbent score to a controlled candidate comparison, a reasoned decision and a version-specific handoff. A justified decision to keep the incumbent saves a potential training run and remains a successful product outcome. Routing/classification and short extraction are the initial task shapes because explanations, error costs and group-level evidence can be assessed against a stable supervised target. A general-purpose training interface remains available through Training Lab for users with prepared data.

The primary differentiation is the guided business decision, including detection of unavailable fields, current-process cost and errors, controlled paired comparisons, rejection of weak evidence, separate final testing and the return path for new feedback. The local engine, model formats and Agent support serve that decision. The corrected implementation can follow these steps without keys, preserves separate task and model identities, and can stop or resume without launching work. In particular, the first candidate now has a direct development decision without requiring a second training cycle, and a task can hand off its precise trained adapter for trial and human correction.

The engineering plan has reached its intended stopping point. Prioritize the existing pilot and task types before expanding training algorithms, generic Agent autonomy, export formats or deployment infrastructure. Track independent first decisions, real-world severe errors, review effort, final acceptance and voluntary repeat use with the denominators in [pilot.md](pilot.md). Actual user interviews and a real workload comparison are necessary to decide where further development pays off. The evidence available today supports the workflow's feasibility; it has zero human-pilot results and provides no measured adoption, saved effort, or real business-quality lift.

### Independent functional and runtime evidence

| Scope | Actual observed result |
|---|---|
| First-decision branch | Two same-title synthetic tasks, each 40 records and independent partitions. The adequate incumbent retained its decision without creating a training run. The other task ran a genuine tiny GPT-2 LoRA on Apple Silicon MPS. |
| Development and review | 32 train, 4 development and 4 final cases; four independent groups on each held-out split. Two real development reports opened with exact task/report identity in both evidence pages, survived reload, and rendered together. A first-candidate decision of insufficient evidence persisted. The final test download is absent from ordinary training exports. |
| Final acceptance | A real independent-test run scored four cases across four groups against a frozen minimum of five groups and recorded `insufficient_evidence`. |
| Correction and return | The precise trained adapter was opened in Chat; two synthetic, human-supplied corrections were registered and approved separately. A held-out group was blocked. Cancel preserved the original revision. Reopened records showed 42 current and 40 original rows, exactly two applications, unchanged frozen development/test cases, valid training membership on both snapshots, and a historical old decision. The new version requires fresh semantic verification and preflight. |
| HF trial export | Actual adapter merge and HF export completed; read-only delivery summary reopened the verified trial artifact, development decision and independent acceptance separately. The HF artifact had no same-case artifact validation. |
| GGUF | A separate synthetic Qwen2 9.74M-parameter CPU LoRA, actual F16 conversion, and pinned native llama.cpp CPU bridge were exercised using existing offline tools. Service and browser each ran one fixed development case from one group at an eight-token limit; both recorded truncation (`completed_with_failures`) and reopened a report-bound receipt. No final-test result or adoption was inherited. |
| Browser and display-only | 1440×900 and 390×844; task identities, evidence navigation and reload, first decision, acceptance, trial and correction forms, delivery handoff, readiness and recheck. Two task records were reopened in display-only mode, write actions were absent or disabled, and 97 workbench files were byte-identical before and after. No JavaScript page errors in the completed checks. Local screenshots under `/tmp/tunesmith-final-review-browser-evidence/` supplement the earlier D3 evidence. |

### Remaining validation and product limits

- **Human pilot:** zero registered participant results; independent completion, adoption, value and reuse rates are not yet measurable. The pilot worksheet is ready. The scripted and actual synthetic runs remain engineering evidence.
- **Runtime coverage:** actual offline MPS training and native CPU GGUF execution were verified on small synthetic models. Neither proves performance or accuracy on a real workload. CUDA, Windows, multi-GPU, remote MLflow, Ollama/LM Studio and other GGUF quantizations were not exercised in this review. Exact-artifact same-case recheck currently supports the GGUF path; the HF merge and its export evidence were verified separately.
- **Task coverage:** raw correction application intentionally supports reversible single-table CSV/JSONL recipes (including strip and whitespace-only normalization). Ambiguous transformations, multi-source compositions and other formats need explicit source recovery before safe append. Group-level acceptance depends on the grouping recorded at the suite freeze. Severe-case markings can prioritize the case table during review, while those interactive markings are not persisted in the report. The reviewer can inspect individual regressions and use the business criteria to judge impact.
- **Quality and launch gates:** the final-pass result from the synthetic task was insufficient evidence and the native GGUF result included truncation. This review gives no decision to adopt a model, launch serving or deploy it. Existing human confirmations, fixed case protection and report-bound checks remain required.
