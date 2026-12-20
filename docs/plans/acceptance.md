# Independent acceptance checklist

[Roadmap](roadmap.md) · [Ticket queue](development-plan.md) · [Receipts](receipts.md) · [Pilot worksheet](pilot.md)

**Status** — A1–A6 and B1–B5 accepted after independent engineering review and corrections. The integrated non-slow unit regression passed 4,399 tests with three skips; two later focused regression cases also passed. V01–V06 have engineering evidence. See the [review receipt](receipts.md). C1–D3 are one remaining implementation assignment for a single final independent review; real human validation remains pending. The implementing model supplies evidence, and the final reviewer checks the resulting tree, including untracked additions and significant tests. Keep engineering quality, actual runtime behavior and real human use as three separate verdicts.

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

## Final verdict

1. **Engineering** — mark each delivered ticket accepted, needs changes or unverified. Require a correction for unsafe launch, test contamination, incorrect evidence attribution, loss of user work or a serious regression. For each finding, record reproduction, impact, fix scope and retest. Retest the affected cards and preserve earlier findings.
2. **Runtime** — name the artifact type and runtime actually checked, the number of independent groups and cases, failures and limits. State explicitly if there is no real run.
3. **Product** — report the pilot counts from the worksheet. Review the original scope if users cannot make independent decisions or have no reason to return. Never mark market or business validation complete from unit tests, demos or rehearsal.
