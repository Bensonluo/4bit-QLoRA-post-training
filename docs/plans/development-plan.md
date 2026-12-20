# TuneSmith development queue

[Product roadmap](roadmap.md) · [Acceptance checklist](acceptance.md) · [Human pilot](pilot.md)

**Next assignment is A6.** A1–A5 passed independent engineering review after corrections. The default sequence is top to bottom. Each row is a separate assignment. Open the linked card, read its dependency receipts and the named implementation and test files. The older development handoff is a history log. There is no need to load it in full.

## Copy this assignment into the implementing model

```text
Implement ticket A6 from docs/plans/development-plan.md in this checkout.
Read the repository instructions, the shared rules and only the linked ticket
plus its phase contract. Check the prerequisite changes in the working tree.
Reproduce the problem or add a failing test, implement the smallest coherent
change, and run the listed checks plus your new tests. Preserve unrelated edits.
Keep work local. Do not publish, deploy, access real customer data or call paid
services. Update this ticket's implementation state and append a short receipt
to docs/plans/receipts.md. Leave final acceptance to the independent reviewer.
Stop at the end of this ticket. Report any unverified behavior explicitly.
```

Replace A6 with the assigned ID. If the prerequisites are missing, identify the first missing ticket and leave this one queued. Multiple models using the same checkout should work sequentially. In particular, avoid overlapping changes in the intake page, training service or shared ledger.

## Ticket order

The implementation state starts at **queued**. Use **working**, **blocked** or **ready for review** as work proceeds. The [receipt ledger](receipts.md) carries the evidence and any follow-up. The independent reviewer records acceptance separately in the review column.

| ID | Scoped outcome | Requires | Implementation | Review |
|---|---|---|---|---|
| [A1](delivery/01-inputs.md#a1) | Detect late-field dependence in a pure preview | — | ready for review | accepted |
| [A2](delivery/01-inputs.md#a2) | Bind input confirmation to the current task and enforce it | A1 | ready for review | accepted |
| [A3](delivery/01-inputs.md#a3) | Surface the keyless decision in the UI and CLI | A2 | ready for review | accepted |
| [A4](delivery/01-inputs.md#a4) | Block incompatible model context before training | — | ready for review | accepted |
| [A5](delivery/01-inputs.md#a5) | Put resume above examples on return visits | — | ready for review | accepted |
| [A6](delivery/01-inputs.md#a6) | Record optional local pilot milestones | A3, A5 | queued | — |
| [B1](delivery/02-baselines.md#b1) | Export a development-only input sheet | A3 | queued | — |
| [B2](delivery/02-baselines.md#b2) | Validate and align current-process predictions | B1 | queued | — |
| [B3](delivery/02-baselines.md#b3) | Score the imported baseline and retain failures | B2 | queued | — |
| [B4](delivery/02-baselines.md#b4) | Present the comparison and a common workload cost estimate | B3 | queued | — |
| [B5](delivery/02-baselines.md#b5) | Save a reasoned pre-training decision | B4 | queued | — |
| [C1](delivery/03-evidence.md#c1) | Derive the next task action from verified records | A5, B5 | queued | — |
| [C2](delivery/03-evidence.md#c2) | Open task evidence from both evaluation pages | C1 | queued | — |
| [C3](delivery/03-evidence.md#c3) | Qualify comparisons and show regressions first | C2, B3 | queued | — |
| [C4](delivery/03-evidence.md#c4) | Add optional minimum independent group criteria | A3 | queued | — |
| [C5](delivery/03-evidence.md#c5) | Bind correction proposals and check holdouts | C1 | queued | — |
| [C6](delivery/03-evidence.md#c6) | Apply reviewed corrections to a new training revision | C5, C3 | queued | — |
| [D1](delivery/04-handoff.md#d1) | Separate adoption, acceptance and export evidence | C3, C4 | queued | — |
| [D2](delivery/04-handoff.md#d2) | Recheck one exported artifact in the intended runtime | D1 | queued | — |
| [D3](delivery/04-handoff.md#d3) | Verify repeat use and compile the review package | A6, B5, C6, D2 | queued | — |

**First handoff** — A1–A5 deliver the first demonstrable slice. A2 and A3 form one release unit. Prepare them in sequence and review them together to avoid shipping a service gate without a user path. Keep A4 and A5 available as independent work while A2/A3 are under review. Hold a review after each phase. A missing human pilot does not block unrelated engineering.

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
