# Phase C · Make the result usable

[Queue and shared rules](../development-plan.md) · [Review cases](../acceptance.md)

Follow one task through its current dataset, run, verified development report, iteration, decision and acceptance. A short display ID, a title or a filename is never a join key. Treat a missing or ambiguous link as unknown. Keep older branches navigable without making them current.

<a id="c1"></a>
## C1 · Resolve the next action for an existing task

**Start** with `ui/components/task_state.py`, `workspace.py`, the existing `next_action` in `src/workbench/intake_service.py`, `task_spec_projection.py` and the run, report, iteration and acceptance readers.

**Build** a pure read model. Preserve the current preparation progress. Join the latest verified records for the selected task and dataset, respecting revision and branch identity. Read once per view or batch. Check that the chosen readers cannot advance or repair jobs as a side effect. Use the following precedence within a verified branch.

| Situation | Offer |
|---|---|
| Input changed, record unreadable or branch uncertain | Review the change, repair or select a branch |
| Active operation or required confirmation | Monitor, review a warning or recover from failure |
| Current final evaluation pending or completed | Finish manual review or inspect outcome and artifact status |
| Valid development comparison awaiting a decision | Review changed cases and record a decision |
| Successful run with no verified development report | Compare on development cases |
| No current run | Resume preparation or reopen the saved first decision |

**Done** when identical task titles cannot cross-link, a prior success cannot hide a current failure, and an unrelated artifact cannot change the action. Exercise paused, stopped, stale, partially unreadable and display-only cases. Prove that browsing causes no record writes or worker launches.

**Checks** — `home_journey_progress_ui`, `workspace_recent_runs_ui`, `training_run_resilience`, `iteration_execution_ui`, `task_spec_projection`.

<a id="c2"></a>
## C2 · Open the same evidence from two pages

**Start** with `ui/views/02_Evaluation.py`, `03_Model_Comparison.py`, `07_Data_Intake.py` and `ui/components/archive_navigation.py`. Reuse `BusinessEvaluationService.list_reports` and verify report ownership.

**Build** a current-task source on both evaluation pages, with one shared selection resolver and a link back to the task. Prefer this source on an explicit task handoff. Preserve domain records, public history, existing cold links and display defaults. Keep final evidence in the protected task review. An empty task view should name its missing step without starting a second training run.

**Done** when navigation from a task opens the intended report, manual source switches remain possible, browser reload resolves safely, an unknown task does not fall back to another task and a public example cannot become local evidence. Test a valid task plus one unrelated task and one corrupt report.

**Checks** — `cold_navigation_ui`, `evaluation_empty_state_ui`, `comparison_empty_state_ui`, `display_tracking_home_evaluation_ui`, `study_archive_navigation_ui`.

<a id="c3"></a>
## C3 · Compare only compatible evidence and show regressions

**Start** with `src/workbench/business_evaluation.py` (`comparison_key`, `verify_evaluation_report`), `evaluation_diagnostics.py` and `ui/components/case_comparison.py`. Reuse B3's process comparison label.

**Build** a comparison eligibility check before presenting an improvement. Verify case identity, answers, purpose, actual prompt, scoring and generation protocols for controlled model comparisons. Allow the same verified fixed suite across training revisions. Keep unsupported domain or legacy pairings browseable side by side with an explicit explanation of which fact is missing. Remove unqualified gain claims for incomparable records.

For aligned binary outcomes, show newly wrong, corrected, still wrong and still correct. Annotate failures and truncations as subsets, retain them in the denominator and show pending human judgments separately. Do not treat missing scores as improvements. Show severe errors first when a business rule or user has identified them. Prefer case-level evidence over an inferred cause.

**Done** when 81/100 becoming 86/100 with nine fixes and four regressions yields 77 still correct and ten still wrong. Swapping the comparison reverses gains and regressions. Shuffling cases preserves counts. A changed scorer, stale suite, duplicate case, mismatched generation or a final report prevents a controlled improvement claim.

**Checks** — `case_comparison_ui`, `case_comparison_evidence_ui`, `business_report_metadata`, `evaluation_diagnostics`, `comparison_summary_resilience_ui`.

<a id="c4"></a>
## C4 · Qualify independent evidence at final acceptance

**Start** with `src/workbench/materialize.py` (`_connected_groups`), `evaluation_suites.py`, `acceptance.py` (`_criteria`, `prepare`, `_result`), `report_summary.py`, `scripts/data_intake.py` and the acceptance form. Existing criteria validation checks an exact field set.

**Build in two small steps.** First derive independent groups for the actual frozen scored cases using existing connected-entity and input rules. Extra reservations on later rounds must not inflate the count. With no trustworthy business grouping, show unknown. Do not reveal test content in a preview. Then add an optional positive minimum-group criterion to the confirmation form and CLI. Include it in the frozen identity when present and enforce it server-side. Old records retain their original identity, criteria and result.

**Done** when eight correct rows from two groups cannot pass a required minimum of three groups. Unknown grouping under a required minimum yields insufficient evidence. No minimum preserves the existing decision. Test transitively linked rows, changed criteria after freezing, re-exposed cases, manual review, tampered results and old records. Never rewrite past acceptance outcomes.

**Checks** — `acceptance`, `acceptance_cli`, `acceptance_ui`, `acceptance_outcome_integrity`, `acceptance_record_identity`, `evaluation_suites`.

<a id="c5"></a>
## C5 · Prepare a correction for review

**Start** with `ui/views/06_Chat.py`, `ui/components/training_handoff.py`, `src/inference/chat_engine.py`, `src/workbench/evaluation_suites.py` and `iterations.py`. The existing standalone handoff trains a new adapter from the base.

**Build** a separate task-bound proposal for user-supplied corrections. Carry the verified source model, parent run, task, data version and group provenance when available. Validate the proposed input and explicit human answer against the current recipe. Detect duplicates, conflicts, shared groups, repeated rendered inputs and protected cases. The workbench may check membership internally without disclosing held-out content. Never promote a model response to a reference label.

**Done** when clean proposals remain pending without training or mutation, an ambiguous task or missing grouping needs review, and known development or test overlap cannot enter training. Do not display hidden test membership details. Legacy standalone corrections stay available and visibly unverified for task use.

**Checks** — `chat_handoff_ui`, `lab_preflight_handoff_ui`, `inference_discovery`, `evaluation_suites`. Add pure proposal tests before the UI action.

<a id="c6"></a>
## C6 · Create an approved new revision

**Start** with C5 proposals and the current `src/workbench/intake_service.py`, `iterations.py`, `iteration_execution.py` and materialization path. Begin with a supported single-table mapping. When a raw source record cannot be reconstructed safely, ask for source data and leave the proposal pending.

**Build** explicit review of the proposed change, source, conflicts and destination. Recheck live revision and holdout membership at apply time. Use the normal data revision and confirmation workflow. Preserve old files, the parent's evidence and the frozen development and test suite. Retain eligible existing training examples. Re-run affected checks before allowing another launch. Keep standalone new training separately labeled.

**Done** when one approved correction can appear once in a new training version after normal checks. Repeated clicks, stale tabs, cancellation and changed holdouts cannot duplicate it or create a partial approval. Verify the before/after frozen cases are identical, the next comparison still uses the parent, and a final test case cannot be recycled.

**Checks** — `iterations`, `iteration_execution_integration`, `iteration_execution_stop_race`, `training_label_gate`, `evaluation_suites`, `chat_handoff_ui`.
