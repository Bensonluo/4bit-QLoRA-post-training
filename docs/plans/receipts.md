# Implementation and review receipts

[Development queue](development-plan.md) · [Acceptance checklist](acceptance.md)

A1–A5 were implemented on 2026-12-20 in one checkout (branch `feature/showcase-workspace`, starting revision `929fc4f`). Independent engineering review accepted A1–A5 after corrections. A6 and subsequent work remain queued.

Append one short section per attempt. Replace this status sentence at the first handoff. Keep original findings and link later corrections to the same ticket. Use project-relative paths and synthetic examples. Keep screenshots and logs with private content outside the repository.

## Implementation template

```text
Ticket and attempt
Starting revision and relevant pre-existing edits
Outcome and changed files, including new files
Behavior before the change and failing test
Behavior after the change and positive, negative and stale-input checks
Exact commands, counts, skipped checks and failure names
Browser route, viewport and local evidence reference if applicable
Old-record compatibility, read-only behavior and remaining limitations
State — ready for review or blocked
```

## Independent reviewer template

```text
Ticket or phase and reviewed tree
Requirements independently exercised and results
Regressions, severity and smallest reproducible example
Engineering verdict — accepted, needs changes or unverified
Runtime evidence — verified, pending or inapplicable
Human evidence — observed counts or pending
Requested follow-up ID, scope and retest
```

## Submissions

Append dated entries below this heading.

### 2026-12-20 · A1 · attempt 1 — ready for review

- Starting revision: `929fc4f`. Pre-existing edits left untouched: `README.md` (modified), untracked `docs/plans/*.md`.
- Changed files: new `src/workbench/input_review.py`, new `tests/unit/test_input_review.py`.
- Before: nothing compared a draft with and without one input; a post-closure field could sit in the input without a word. Failing test: `test_suspect_input_changes_eight_rows_from_ready_to_conflict` (module missing).
- After: `preview_input_exclusion` / `rank_input_risks` / `suggest_review_columns` run the real `preview_recipe` on the sample with and without a column. Positive: 8 rows go ready → conflict when `closure_action` is dropped. Negative: a neutral column reports `unchanged`, 0 rows. Read-only: preview leaves session dump, recipe digest and revision unchanged. Last input is reported, not removed; a non-input column raises `ValueError`. Field-name hints only rank, they never gate.
- Commands: `pytest -q --no-cov tests/unit/test_input_review.py tests/unit/test_baseline_analysis.py tests/unit/test_scenario_matrix.py` → 73 passed before A2's gate existed; after A2 the one test that applies a keyless analysis states the confirmation first. `ruff check`, `ruff format --check`, `mypy` on the new file: 0 findings for the file.
- Limitations: the comparison is on the sample only (full-data effect is not previewed); name hints are Chinese/English substrings.

### 2026-12-20 · A2 · attempt 1 — ready for review

- Changed files: `src/workbench/intake_models.py` (`InputConfirmation`, `InputConfirmationBinding`, `IntakeSession.input_confirmation`), `src/workbench/input_confirmation.py` (new), `src/workbench/intake_service.py` (`confirm_inputs`, gate in `apply_analysis`, stale label verification after an input change, `project_root`), `src/workbench/training_runs.py` (gate on automatic resume, `prepare`, `start`), `src/workbench/demo_task.py` (`is_builtin_example`), new `tests/unit/test_input_confirmation.py`.
- Before: a direct `apply_analysis(model="baseline-deterministic")` stored any mapping, including one whose only discriminating input is written after the answer exists. Failing test: `test_unconfirmed_keyless_apply_is_rejected_without_a_revision_change`.
- After: positive — confirmed inputs are applied and survive reload; a deliberately confirmed post-closure task prepares (8 ready) and starts. Negative — unconfirmed apply, prepare and start are refused and the revision does not move; `available_columns` cannot be omitted, empty, duplicated, unknown, the target or a group. Stale — a revision other than the page's is refused; a changed input set makes sample confirmation, full-data report, dataset, pairing and label verification stale; a changed source invalidates the confirmation; a launch from an old view is refused. Old snapshot without the field loads. Built-in example is recognised by content digest, never by file name. Agent path unchanged.
- Found during the work: after the inputs changed, `label_verification` still reported 「verified」; it is now attached only while `full_data_is_current`.
- Commands: `pytest -q --no-cov tests/unit/test_input_confirmation.py` → 14 passed. Named checks `data_intake`, `intake_snapshot_identity`, `contrast_source_view`, `label_verification_source_view`, `training_label_gate`, `temporal_intake_entrypoints` → in the combined run below, no failure.
- Limitations: the service trusts the operator's statement (by design, the product does not infer availability); write methods other than `apply_analysis` / `load` return state without the re-attached label verification.

### 2026-12-20 · A3 · attempt 1 — ready for review

- Changed files: new `ui/components/input_confirmation.py`, `ui/views/07_Data_Intake.py`, `ui/components/agent_settings.py`, `scripts/data_intake.py`, `docs/agent-setup.md`; new tests `tests/unit/test_input_confirmation_ui.py`, helper `tests/unit/keyless_confirmation.py`.
- Before: the keyless form generated an analysis of any upload without asking when prediction happens; the CLI had no way to state it. Failing test: `test_generating_without_a_moment_is_refused_and_writes_nothing`.
- After: with no analysis service configured (no saved settings, no key) the keyless entry opens by itself; the Agent settings panel stays above it. On the operator's own data the form shows what the model receives for the first row, the first input whose removal changes the most results with an explicit 「排除」 / 「保留」 choice, and the 「预测时刻」 box; nothing is written before 「生成」. CLI: `baseline-analyze --prediction-moment … --available a,b [--expected-revision N]`; a draft input missing from `--available` is refused by name with the draft's inputs; stdout stays JSON. Display-only mode shows the question with every control disabled and executes no write SQL. Three demo shapes remain usable without a statement.
- Fixture adaptations (no test deleted, no assertion weakened): 51 existing keyless tests use custom data and now state the confirmation first — `confirm_inputs(...)` before service applies, `state_moment(page)` before page generation, `--prediction-moment/--available` on CLI calls. Tests whose fixture keeps 「处理结果」 as an input state the moment 「工单结案后复盘（此时处理结果已存在）」.
- Commands: `pytest -q --no-cov` over `data_intake intake_snapshot_identity contrast_source_view label_verification_source_view training_label_gate temporal_intake_entrypoints baseline_analysis_ui baseline_form_defaults data_intake_ui intake_display_readonly_ui contrast_cli readme_alignment product_journey page_journey demo_cli baseline_analysis input_confirmation input_review workbench_training_runs data_materialize` → 388 passed, 0 failed (after the last CLI fixture fix; the run before it was 387 passed / 1 failed in `test_baseline_cli_prints_canonical_tail_and_next_steps_line`). Second run with `input_confirmation_ui`, `ui_runtime` → 284 passed. `ruff check .` and `ruff format --check`: clean.
- Browser: isolated local dashboard, Playwright Chromium. At 1440 × 900, the keyless entry opens without a provider. After choosing answer `category` and group `ticket_id`, the form shows the first row, a `closure_action` warning affecting 12 synthetic rows, and both choices. Generation without a moment is refused without a task write. Excluding the closure action and stating the moment applies the analysis. At 390 × 844 there is no horizontal overflow. Historical screenshots are retained locally.
- Known separate failure at the time of writing: the A4 model-length conflict (`product_journey` open-generation case) — resolved by A4 below.
- Limitations: AppTest cannot assert an expander's open state; that fact is from the browser screenshot. The first-risk example shows one conflicting pair.

### 2026-12-20 · A4 · attempt 1 — ready for review

- Changed files: new `src/workbench/model_capacity.py` and `tests/unit/test_model_capacity.py`; `src/workbench/training_runs.py` (`prepare`, `start`); `src/workbench/training_plans.py` (`_model_facts`, `probe`); tests `test_product_journey.py`, `test_workbench_training_runs.py`, `test_workbench_training_cli.py`, `test_workbench_training_ui.py`, `test_training_plans.py`.
- Before: a run with every row short still failed in the position embedding, because both data paths pad each sequence to the requested training length (`DataCollator`, answer-only protocol). The token preflight counts real tokens only, so prepare and start passed 256 for a 64-position base. Failing test: the open-generation journey (256 on a 64-position fixture).
- After: `model_context_capacity` reads the declared position count from the local `config.json` (`max_position_embeddings`, `n_positions`; yarn/longrope/dynamic/linear scaling applies the stated factor). `prepare` records `context_capacity` and blocks with code `context_capacity_exceeded`, naming requested length, limit and source, plus the corrective action. `start` re-reads the limit before any launch, so a stale prepared run cannot start even with `acknowledge_warnings=True`. `probe` (recommended plan) reports the same coded issue.
- 64/64 and 256/256 train end to end with real adapters and manifests. The journey fixture is now `build_model(directory, n_positions)`; the open-generation journey requests 64, and a 256-position base covers 256.
- Missing metadata: a `context_capacity_unknown` warning in the run record and `context_capacity["note"]`; `start` then requires warning acknowledgement. An architecture with neither key is not assigned a limit: nothing is downloaded, no universal limit is assumed, the request is never shortened.
- Positive, negative and stale cases: at the limit, prepare and start pass; over the limit, prepare blocks and no worker starts; at launch, a limit lower than at prepare is refused; unknown metadata is named.
- Exercise: manual `TrainingRunService.prepare` / `start`; recommended plan `probe` (65 blocked with the coded issue, 64 passes); CLI `train-prepare` through the real service (stdout JSON: `status: blocked`, `context_capacity`, the coded issue); UI (a blocked run shows the message as an error and no start button).
- Industry reference (searched this iteration): Unsloth raises an explicit error that names `max_position_embeddings` and how to raise it (unslothai/unsloth PR #1236); LLaMA-Factory's `configure_rope` derives the effective length as declared count × scaling factor and otherwise only warns (issues #5952, #1092). Adopted: an explicit, explained refusal with the limit and a corrective action, and the scaling-factor reading. Not adopted: silent RoPE extension.
- Commands: `pytest -q --no-cov` over `model_capacity training_plans workbench_training_runs product_journey intake_training_preflight workbench_training_cli workbench_training_ui answer_supervision_workbench` → 177 passed. Full non-slow suite run during A4 → 4264 passed, 3 skipped (13 min). `ruff check .` and `ruff format --check .` clean. `mypy src/workbench/model_capacity.py` clean; `training_runs.py` and `training_plans.py` keep the files' existing untyped-record errors, neither introduced nor fixed here.
- Limitations: the limit comes from configuration only; weights are not inspected, so a base whose real limit differs from its `config.json` is not caught. Generation past the limit during evaluation is not checked here.

### 2026-12-20 · A5 · attempt 1 — ready for review

- Changed files: `ui/components/task_state.py` (`resume_task`, `resume_label`), `ui/components/workspace.py` (first-screen row and caption); new `tests/unit/test_home_resume_ui.py`.
- Before: a returning user had to scroll past the examples and history to 「继续业务任务」 to find a task. Failing test: `test_first_screen_resumes_the_most_recently_updated_task` (no `ts-resume-task`).
- After: in local mode with at least one readable task, the first row shows a primary 「继续「<goal>」」 for the most recently updated task and 「创建业务任务」 beside it; a caption names the task's state, file and short id. The task list, search, paging and per-task actions are unchanged below. New users keep the sample-first first screen; display-only keeps 「浏览最近创建的任务」 and shows no resume action.
- Choice: the highest `updated_at` among readable tasks (corrupt rows are already excluded by the tolerant listing); ties keep the stored order; a record with no update time is used only when no task has one.
- Verified: one task (the click opens it; revision and stored snapshot unchanged; the other task untouched); no tasks; six tasks (search, paging, four cards, all button keys distinct); a corrupt row; two identical titles; a long goal (label capped, full goal in the caption); a display-only visit writes nothing.
- Browser: isolated local workspace, Playwright Chromium. At 1440 × 900, the button is at y=164 with no exception or horizontal overflow. At 390 × 844, the button is at y=223 with a width of 350 and no overflow. Tapping opens the correct task without changing its revision. Historical screenshots are retained locally.
- Industry reference (searched this iteration): the Resume Prompt pattern (ui-patterns.com: one clear continue action for the most likely item, one line of context on where the user stopped, 「start something new」 beside it, placed on the first screen) and PocketCode's Resume card (ordered by last modification, separate empty state). Adopted all four points. Not adopted: a dismiss control (C1 owns later lifecycle states).
- Commands: `pytest -q --no-cov` over `home_resume_ui home_journey_map_ui home_journey_progress_ui showcase_workspace_ui workspace_recent_runs_ui home_display_entry_ui home_empty_state_ui example_resilience_ui workbench_polish_ui register_unification_ui` → 70 passed. `ruff check .` and `ruff format --check .` clean.
- Limitations: 「most recently updated」 is the last stored revision, not the last opened. AppTest cannot assert visibility without scrolling; that fact comes from the browser check.
- Commands: full non-slow suite with A1–A5 in place, run alone → `4274 passed, 3 skipped` (13 min). A first full run made while other local test runs and a preview server were active ended `7 failed, 4267 passed`; the two files named in that log (`workbench_training_ui`, `training_plan_ui`) passed on their own (38 passed) and in the clean run. The cause of that run's failures was not established beyond the load difference; AppTest timeouts under load are the working assumption.
- `ruff check .` and `ruff format --check .` clean; `git diff --check` clean.
- Not run: `slow`-marked tests, real-GPU training, any external model service.

### 2026-12-20 · A1–A5 · independent review and corrections

- A1: reviewed real sample rendering and the late-field counterexample. Conflict examples now contain two genuinely contradictory answers, with bounded displayed rows. A neutral field's removal can preserve conflict counts while still changing its rendered input. The UI inspects any chosen field and automatically ranks up to eight candidates.
- A2/A3: entering a prediction moment previously approved every draft input, including unreviewed late information. A separate explicit field selection now controls permission. The service verifies the parsed source view, target and grouping. Reconfirming an unchanged statement is idempotent. Changing the statement invalidates current sample approval, partition eligibility, pairing and blind verification. Restrict the content-identified demo shortcut to its documented mapping. The local keyless action receives primary emphasis when the analysis provider is unavailable.
- A2 launch check: a caller could submit an old task object after the live task changed. Keyless launch now requires the current intake store, which the task page, CLI, iteration service and iteration worker pass into the existing launch interface. The service reloads and verifies the prepared task and current approval before committing the start marker. A changed caller-side model label cannot bypass the prepared keyless snapshot check.
- A4: model context capacity uses the declared position count. A RoPE scaling factor alone cannot establish a larger supported sequence length. Unknown capacity warnings now reach both the manual acknowledgement control and the automatic iteration pause. Startup checks the current capacity again. The Pydantic dependency floor is declared as 2.12 for the existing conditional serialization of optional historical fields.
- A5: verified the returning-task primary action in a scratch workspace at 1440 × 900 (top approximately 164 px) and 390 × 844 (top approximately 223 px). The narrow viewport had no horizontal overflow. The tap opened the intended task. Desktop browser exercise of the first-contact fixture refused the unselected closing-action field. After exclusion and explicit input confirmation, the page reported all eight sample conflicts. Synthetic screenshots are retained locally outside the repository.
- Independent targeted regression after launch corrections: 302 passed across 13 modules, including the input confirmation regressions, real tiny-model journeys, recovery, training and iteration services, CLI, page tests, home resume and documentation. An earlier 354-test run passed 352 tests and failed two fixtures. Both were repaired and passed in the later run. The previous full attempt stopped after 843 passed, 10 skipped and six setup errors because the outer sandbox prevented the project's own custom scoring isolation. The final full non-slow unit suite ran with the local permissions needed for those isolation tests. Command: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 venv/bin/python -m pytest -q --no-cov --tb=short -m 'not slow' tests/unit`. Result: **4,283 passed, 3 skipped, 0 failures** in 553.77 seconds. All six previously blocked custom scoring integration tests passed. Ruff lint and formatting checks and Git diff checks also passed.
- Engineering verdict: A1, A2, A3, A4 and A5 accepted. V01–V03 and the A5 portion of V04 passed. The A6 milestones portion of V04 will be reviewed after A6 is implemented.
- External business use, paid model providers and a real consumer-GPU training workload remain pending. The exercised model artifacts are synthetic tiny-model integration evidence. A6 and later phases are outside this implementation.
