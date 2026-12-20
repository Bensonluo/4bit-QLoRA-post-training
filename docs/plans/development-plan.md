# TuneSmith development queue

[Product roadmap](roadmap.md) · [Acceptance checklist](acceptance.md) · [Human pilot](pilot.md)

**Engineering review complete — A1 through D3 (20/20 accepted).** The integrated implementation and independent corrections have passed review. The [final verdict](acceptance.md#independent-final-review) records the validated scope, real offline runtime results and outstanding human pilot. There are no outstanding implementation tickets in this roadmap; pilot outcomes determine the next product work.

## Completed implementation assignment (historical)

```text
Complete the entire remaining TuneSmith roadmap: C1, C2, C3, C4, C5, C6,
D1, D2 and D3 from docs/plans/development-plan.md in the current checkout.
A1–A6 and B1–B5 are already accepted and must retain their behavior.

Read the repository instructions, the roadmap, this queue, both remaining
phase cards (delivery/03-evidence.md and delivery/04-handoff.md), the relevant
receipts and acceptance.md. Verify the starting tree and existing records.
Implement all nine tickets according to their dependencies and the contract
on each card. Run focused checks during implementation; fix failures and
continue to the next eligible ticket without requesting an intermediate
review or stopping at C1, C6 or D1. If one ticket has a genuine blocker,
document the dependency, make progress on independent tickets, and revisit it.

Keep work local. Preserve existing user records and unrelated edits. Use
isolated synthetic data and existing offline tooling. Do not publish, deploy,
access real customer data, call paid services or install/download a missing
delivery runtime or model. A missing real-runtime or human-pilot observation
remains pending evidence; complete the runnable implementation and synthetic
rehearsal independently.

At the end, run the integrated regression set, full offline non-slow unit
suite, lint, formatting, documentation and isolated browser checks. Correct
failures where possible. Update all nine ticket states and receipts, include
the exact test commands, pass/fail/skip counts, changed files, runtime
verification and pending evidence. Keep review status for the final reviewer.
Return one final delivery report only after C1–D3 are complete, or after all
authorized work has been exhausted and any irreducible blocker is identified.
```

## Remaining implementation in one pass

Read the full linked cards for entry points, tests and precise behavior. The default execution order is C1–C6, then D1–D3. After each ticket, use its focused tests and record a concise receipt while continuing work.

| Ticket | Required implementation | Completion evidence |
|---|---|---|
| [C1](delivery/03-evidence.md#c1) | Derive a task's next action from its current verified data, first decision, run, comparison, iteration and final acceptance. Reuse read-only readers; make the task overview and task page reflect the actual state. | Correct action for two identically named tasks, failed/paused/stale/ambiguous branches and display-only mode. Browsing writes nothing and starts no jobs. |
| [C2](delivery/03-evidence.md#c2) | Add a shared current-task evidence selector to both evaluation pages. Preserve explicit task handoff, source switching, history, cold links and a link back to the task. | The intended report opens and survives reload. An unknown task, missing report, unrelated task or public example cannot certify a local task. |
| [C3](delivery/03-evidence.md#c3) | Verify comparison eligibility; distinguish process from controlled model evidence. Present new regressions, corrections, remaining errors, failures and truncations, and pending reviews. Prioritize severe errors. | For 100 aligned cases, 81 to 86 correct equals nine corrections, four regressions, 77 still correct and ten still wrong. Swapping or shuffling reconciles; mismatched scorers, cases, generation or final-test reports cannot produce an unqualified improvement. |
| [C4](delivery/03-evidence.md#c4) | Derive independent groups for scored frozen cases; add an optional minimum-group criterion to final acceptance UI and CLI and enforce it in the frozen contract. | Eight correct cases from two groups cannot meet a minimum of three. Unknown groups yield insufficient evidence when required; legacy criteria and historical outcomes retain their identity. |
| [C5](delivery/03-evidence.md#c5) | Create a task-bound correction proposal from explicit human input/answer with model/run/data/group lineage. Check conflicts, duplicates and holdout overlap. Preserve standalone corrections. | Pending proposals neither train nor mutate data. Ambiguity requires review and protected examples or groups cannot enter training. No hidden test content is disclosed. |
| [C6](delivery/03-evidence.md#c6) | Apply approved eligible corrections via the normal revision and confirmation workflow. Recheck live revision, group and case membership before materializing a new training version. Preserve the parent and frozen development/test cases. | A valid correction appears once in the new version; stale/double submissions and changed holdouts are handled safely. The new version remains comparable to the parent. |
| [D1](delivery/04-handoff.md#d1) | Present the selected model's development adoption decision, independent final acceptance, and exact exported-artifact verification as distinct facts, with lineage and limitations. | An accepted adapter cannot certify a different merged or quantized artifact. Old/missing evidence is readable; reviewing creates no registry or deployment mutations. |
| [D2](delivery/04-handoff.md#d2) | Reuse the available local GGUF generation/runtime path to recheck the exact selected artifact on common development cases; expose runtime readiness and reopen the verification receipt. | Match, divergence, truncation, mismatched identity and unavailable runtime are demonstrated. Verify an actual converted artifact if authorized offline tools and weights are already available; otherwise record that real-runtime evidence as pending. |
| [D3](delivery/04-handoff.md#d3) | Rehearse a complete local task through comparison, decision, candidate, restart, correction batch, new version and handoff; rehearse a separate task that stops with a justified incumbent decision. Update entry guidance and assemble the final review package. | Both tasks survive reopening; the final integrated regression, isolated browser replay, holdout/identity checks, ledger and limitations are recorded. Real human-pilot counts remain separate from rehearsal. |

Dependencies remain defined in the ticket table. If an implementation is blocked, C4 may proceed independently of C1–C3, C5 follows C1, and D1–D2 can proceed once C3/C4 are ready. C6 and D3 must verify their prerequisites before they are marked ready. Do not create an artificial dependency on an intermediate reviewer.

## Integrated handoff requirements

- Complete each remaining card's implementation and named tests. Keep its receipt in [receipts.md](receipts.md). Mark implemented tickets **ready for review** and genuine blockers **blocked**, with the exact reason and remaining work. Leave the review column for independent acceptance.
- Exercise V07–V12 from [acceptance.md](acceptance.md), and rerun the A/B regression paths V01–V06. Use the existing local tiny-model scenarios for actual training/runtime integration when available. Capture actual case counts and verified artifact identities without publishing private outputs.
- Run targeted checks as work progresses, then run the combined [regression and browser checks](acceptance.md#regression). The completion report must cover the complete remaining scope, including two task branches, restart, stale state, display-only behavior, and failure paths.
- Report final engineering results, actual artifact/runtime verification, and real-user pilot status separately. Leave unavailable human participation and real-runtime evidence pending while completing all independent engineering work. The final reviewer will evaluate the entire delivered implementation once.

## Ticket order

The implementation state starts at **queued**. Use **working**, **blocked** or **ready for review** as work proceeds. The [receipt ledger](receipts.md) carries the evidence and any follow-up. The independent reviewer records acceptance separately in the review column.

| ID | Scoped outcome | Requires | Implementation | Review |
|---|---|---|---|---|
| [A1](delivery/01-inputs.md#a1) | Detect late-field dependence in a pure preview | — | ready for review | accepted |
| [A2](delivery/01-inputs.md#a2) | Bind input confirmation to the current task and enforce it | A1 | ready for review | accepted |
| [A3](delivery/01-inputs.md#a3) | Surface the keyless decision in the UI and CLI | A2 | ready for review | accepted |
| [A4](delivery/01-inputs.md#a4) | Block incompatible model context before training | — | ready for review | accepted |
| [A5](delivery/01-inputs.md#a5) | Put resume above examples on return visits | — | ready for review | accepted |
| [A6](delivery/01-inputs.md#a6) | Record optional local pilot milestones | A3, A5 | ready for review | accepted |
| [B1](delivery/02-baselines.md#b1) | Export a development-only input sheet | A3 | ready for review | accepted |
| [B2](delivery/02-baselines.md#b2) | Validate and align current-process predictions | B1 | ready for review | accepted |
| [B3](delivery/02-baselines.md#b3) | Score the imported baseline and retain failures | B2 | ready for review | accepted |
| [B4](delivery/02-baselines.md#b4) | Present the comparison and a common workload cost estimate | B3 | ready for review | accepted |
| [B5](delivery/02-baselines.md#b5) | Save a reasoned pre-training decision | B4 | ready for review | accepted |
| [C1](delivery/03-evidence.md#c1) | Derive the next task action from verified records | A5, B5 | ready for review | accepted |
| [C2](delivery/03-evidence.md#c2) | Open task evidence from both evaluation pages | C1 | ready for review | accepted |
| [C3](delivery/03-evidence.md#c3) | Qualify comparisons and show regressions first | C2, B3 | ready for review | accepted |
| [C4](delivery/03-evidence.md#c4) | Add optional minimum independent group criteria | A3 | ready for review | accepted |
| [C5](delivery/03-evidence.md#c5) | Bind correction proposals and check holdouts | C1 | ready for review | accepted |
| [C6](delivery/03-evidence.md#c6) | Apply reviewed corrections to a new training revision | C5, C3 | ready for review | accepted |
| [D1](delivery/04-handoff.md#d1) | Separate adoption, acceptance and export evidence | C3, C4 | ready for review | accepted |
| [D2](delivery/04-handoff.md#d2) | Recheck one exported artifact in the intended runtime | D1 | ready for review | accepted |
| [D3](delivery/04-handoff.md#d3) | Verify repeat use and compile the review package | A6, B5, C6, D2 | ready for review | accepted |

**Delivery boundary** — A1–B5 provide the accepted input and first-decision foundation. C1–D3 finish the evidence, revision, handoff and repeat-use workflow as a single implementation assignment. Run focused checks and keep receipts as work progresses; bring the combined result to independent review after D3. A missing human pilot does not block unrelated engineering.

## Shared implementation rules

- Work from the current tree. Record the starting revision and existing edits. Preserve the public page routes, older task readability and the existing protected demo path. Keep new source comments, tests and engineering documentation in English. Follow the existing user-facing localization pattern.
- Reuse service validation from both the UI and CLI. Keep authoritative state in the existing record owners. Presentation state cannot establish permission, data identity, user consent or acceptance. Keep the goal-based path separate from direct Training Lab experiments.
- Use synthetic fixtures, test-local stores and offline tiny models. Keep existing workbench records, model caches and historical validation files intact. Verify display-only behavior server-side. Do not add external telemetry or send records to a remote service.
- Add or extend tests for a positive path, a rejected or ambiguous input and a reload or stale-state case when state is involved. Preserve established guarantees. If an intended behavior changes an old assertion, replace it with an equally specific assertion and explain the change.
- Keep new data formats versioned and bounded. Current task, revision, source, suite, protocol and artifact identity must be checked where relevant. A stale view must not overwrite a newer choice. Keep final test prompts, answers and outputs out of development, agent requests, correction sheets and pilot logs.
- Leave unrelated framework migrations, training methods, dependency upgrades, publishing and deployment outside this assignment. Record real-user validation separately. Never infer adoption from a successful run.

## Running a card

Test names on cards are exact discovery targets under `tests/unit/`, with the `test_` prefix and `.py` suffix omitted. For example, the A1 starting checks from the repository root are:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 venv/bin/python -m pytest -q --no-cov tests/unit/test_baseline_analysis.py tests/unit/test_scenario_matrix.py
```

Use the active project interpreter if the environment has a different name. Run the new tests as well as the named targets. Keep a red/green record. Include the command, count, skips, failure names and the exact scope run. For changed Python files run `venv/bin/python -m ruff check` and `venv/bin/python -m ruff format --check` with the explicit changed paths. Run `git diff --check` and include new untracked files in the handoff inventory.

For a UI ticket use the [browser checks](acceptance.md#browser) in addition to automated tests. Record the observable result and a local screenshot reference for each material behavior change. No requirement to commit, upload screenshots or create a pull request.
