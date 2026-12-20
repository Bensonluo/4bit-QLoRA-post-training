# Phase A · Prevent incorrect starts

[Queue and shared rules](../development-plan.md) · [Review cases](../acceptance.md)

Use the existing analysis, confirmation and revision flow. Work on the keyless single-table path first. Preserve the current forecast prohibitions, the richer agent path and the read-only example browser. The page and CLI must both expose a way to satisfy any new service requirement.

<a id="fixture"></a>
## Synthetic counterexample

Build this fixture inside the tests using UTF-8 CSV and distinct ticket numbers. Use the first four message pairs for the sample and all twelve for full validation. No real customer data is needed.

```python
rows = []
for number in range(1, 13):
    message = f"Package issue {number}"
    rows.append((2 * number - 1, message, "replace", "quality"))
    rows.append((2 * number, message, "carrier claim", "shipping"))
# Columns in order: ticket_id, first_message, closure_action, category.
```

Set the goal to classify at first contact. Choose category as the answer and ticket_id for grouping. The desired input is first_message. On the original build, retaining closure_action produced eight ready sample rows. This fixture reproduced two successful pairing rounds and five blind answers based solely on the action. With simulated approvals, the 24-row full CSV reached partitioning. Removing the action makes four conflicting sample pairs, eight affected rows. A later audit after closure is a legitimate control task. A valid control with unique informative messages must still reach preflight.

<a id="a1"></a>
## A1 · Show the effect of one suspect input

**Start** with `src/workbench/baseline_analysis.py`, `recipes.py`, `scenario_specs.py` and `tests/unit/test_baseline_analysis.py`. Trace how unexcluded fields receive `available_at_prediction=True` and how preview conflicts are computed.

**Build** a side-effect-free preview helper. Given a draft mapping and one selected column, show inputs, conflict counts, affected row IDs and what would remain after exclusion. Use the real rendering and conflict rules on the same sample. Report sample scope, a count and up to three example pairs ordered by source row. A field name may suggest review. Only an operator determines availability. Handle the last input explicitly.

**Done** when the fixture changes from zero to eight affected rows, a neutral column leaves results unchanged, and preview leaves revision, recipe and saved checks unchanged. A field with a neutral name but the same data must still be inspectable. No training gates in this card.

**Checks** — `baseline_analysis`, `scenario_matrix`. Add a paired regression case. Keep manual scenario runs in a temporary output path.

<a id="a2"></a>
## A2 · Bind the operator's decision

**Start** with `src/workbench/intake_models.py`, `intake_service.py`, `recipes.py` and `training_runs.py`. The validator in `recipes.py` already requires every active recipe input to be available. Preserve that invariant.

**Build** explicit confirmation of the prediction moment and the set of available input columns for a new custom keyless analysis. A draft may be inspected before confirmation. Only confirmed inputs may become an approved recipe. Keep pending selections outside a valid training recipe. Bind the decision to the task, relevant source/schema, mapping, moment and current revision at confirmation. Reuse existing invalidation on meaningful changes. Reject a stale submission and prevent a direct service call from supplying default inferred approval.

**Boundaries** — Old snapshots and prior evidence remain readable. An old unconfirmed mapping needs explicit review before a new governed launch. Preserve existing immutable runs. Recognize built-in examples by the existing content check, never by filename. Do not re-prompt for a harmless reload. Keep explicit human sample/full-data approvals and blind verification.

**Done** when the first-contact case cannot proceed with an unresolved late field, a deliberately confirmed post-closure task can proceed, and changing inputs invalidates the old pairing, supervision and launch eligibility. Demonstrate direct-service enforcement and old-snapshot loading. Coordinate any fixture adaptations with A3.

**Checks** — `data_intake`, `intake_snapshot_identity`, `contrast_source_view`, `label_verification_source_view`, `training_label_gate`, `temporal_intake_entrypoints`.

<a id="a3"></a>
## A3 · Expose the decision in the keyless UI and CLI

**Start** with `ui/views/07_Data_Intake.py`, `ui/components/agent_settings.py`, `scripts/data_intake.py` and `docs/agent-setup.md`. Use the A1 helper and A2 service. Keep existing form restoration and temporal controls.

**Build** a prominent keyless action when no analysis provider is configured. Keep the agent path accessible. Ask when the decision happens and show exactly what the model will receive. Offer the side-by-side preview with an explicit exclude or confirm choice. Show the first risk and how to repair it. Add equivalent documented CLI arguments or a confirmation step with current-revision checks. Keep machine output parseable and secrets out of logs.

**Done** when a custom CSV can be corrected without a key, a renamed upload does not acquire demo defaults, and all three demo shapes remain usable. Verify changing the answer, navigating away and returning, a stale tab, a legitimate post-closure use and display-only mode. Update affected usage, demo and CLI examples together. Do not claim that the product can infer business availability.

**Checks** — `baseline_analysis_ui`, `baseline_form_defaults`, `data_intake_ui`, `intake_display_readonly_ui`, `contrast_cli`, `readme_alignment`, `product_journey`. Record the known A4 failure separately until fixed.

<a id="a4"></a>
## A4 · Catch a known model length conflict before launching

**Start** with `tests/unit/test_product_journey.py::test_open_generation_journey_to_real_trained_adapter`. The original tiny GPT-2 fixture has 64 learned positions and the open-response journey requests 256 tokens. The prepared run failed in the position embedding. Increasing only capacity or lowering only length passed in separate controls.

**Build** a shared capacity check from the local configuration already read by `src/workbench/training_plans.py`. Apply it to manual `TrainingRunService.prepare` and revalidate before start, including stale prepared runs. Check how fixed padding and effective sequence length interact. Keep token-only preflight distinct from a verified model limit. Do not download weights, silently clamp input, assume a universal context limit or drop EOS checks. Show requested length, supported limit, source and a corrective action. Document any architecture where capacity cannot be established.

**Done** when 64/256 is a negative test that cannot start a worker even with warning acknowledgement, 64/64 and 256/256 work with fitting inputs, and missing metadata is clearly identified. Restore the positive open-generation journey with a compatible fixture and preserve its real adapter and manifest assertions. Exercise manual and recommended plans, CLI and UI.

**Checks** — `product_journey`, `training_plans`, `workbench_training_runs`, `intake_training_preflight`, `workbench_training_cli`, `workbench_training_ui`, `answer_supervision_workbench`.

<a id="a5"></a>
## A5 · Resume before browsing samples

**Start** with `ui/components/workspace.py` and `task_state.py`. Reuse the existing task identity and selection action.

**Build** a first-screen resume action in local mode when there are existing tasks. Choose the most recently updated readable task deterministically and preserve the task list, search and examples. Avoid duplicate widget keys. Keep the current sample-first experience for new users and the read-only showcase. C1 supplies later lifecycle states.

**Done** when resume is visible and clickable without scrolling at 1440 × 900 and 390 × 844 with one existing task. Verify no tasks, more than four tasks, a corrupt item, two identical titles and a display-only visit. Opening a task must not alter its revision.

**Checks** — `home_journey_map_ui`, `home_journey_progress_ui`, `showcase_workspace_ui`, `workspace_recent_runs_ui`, `home_display_entry_ui`.

<a id="a6"></a>
## A6 · Capture pilot milestones without collecting business data

**Start** with `src/workbench/funnel_report.py`, the existing sidebar snapshot and the [worksheet](../pilot.md). The snapshot reports current positions. Keep that meaning.

**Build** a small optional local recording mechanism for meaningful transitions, help and exit, with a manual export. Allow only a random local pilot ID, stage, event kind, elapsed time, assistance category and workflow version. Keep free-text reasons on the observer's private worksheet. Default to off. Do not instrument browsing or send data. The observer can start with the worksheet before implementation.

**Done** when a refresh produces no duplicate milestone, a deliberate revision can revisit a stage, and disabled, read-only and failed-write cases cannot disrupt task execution. Check exported fields against an allowlist, including a fixture with sensitive-looking column names. Never infer success or correctness from clicks.

**Checks** — `funnel_report`, `intake_display_readonly_ui`, `intake_readonly`. Add event replay and export tests.
