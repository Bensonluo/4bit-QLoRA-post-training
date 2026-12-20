# Phase B · Compare the current process before training

[Queue and shared rules](../development-plan.md) · [Review cases](../acceptance.md)

The first version accepts local predictions for classification and extraction. The user can still launch a valid training run without an incumbent. Missing evidence must be visible. The person diagnosing a task may finish without installing weights or configuring an agent.

## Interface shared by B1–B5

Use the existing verified fixed development suite and its case IDs. Keep reference answers, group IDs and raw source rows local. Export a CSV with `case_id,instruction,input` and accept a separate CSV with `case_id,prediction`. Use a versioned local manifest to bind the task, suite, development-case identity, input rendering, protocol, expected count and method label. The user selects the manifest when importing. File names, case order and model names are insufficient identity.

Keep externally produced outputs as explicitly attributed baseline evidence. They cannot supply verified model provenance. A **process comparison** allows different implementations on the same business cases under the same judgment rules. A **controlled model comparison** additionally requires the verified model, prompt and generation contracts already used by the workbench. Never relabel the first as the second.

<a id="b1"></a>
## B1 · Export only the frozen development inputs

**Start** with `src/workbench/evaluation_suites.py`, especially `evaluation_cases` and `evaluation_case_id`. Check `business_evaluation.py` for protocol identity. Add a focused service and test module.

**Build** a preview and explicit local export from a current frozen suite. Show case count and which input fields leave the workbench. If no suite exists, route the user to the existing freeze step. Preserve exact values and use the project's spreadsheet safety conventions. Explain any escaping or unsupported values. Reject stale references and honor read-only mode.

**Done** when export works offline, the same suite retains stable case identities, and final test cases, answer fields and hidden metadata are absent. Test commas, quotes, newlines, leading zeros, Unicode and formula-like cells. Assert export does not mark the test set as revealed.

**Checks** — `evaluation_suites`, `eval_suite_cli`, `answer_sheet`. Add an export fixture with separate train, development and test sentinel values.

<a id="b2"></a>
## B2 · Align returned predictions before saving

**Start** with the B1 manifest and CSV reader conventions in `src/workbench/sources.py`. Use a local service that supports a dry preview. Keep raw imported values separate from operator metadata.

**Build** strict case alignment. Validate encoding, header, duplicate columns, bounded file and row sizes, task, suite and protocol. Preserve case IDs as strings. Reject duplicate IDs, unknown IDs and stale manifests. Show missing or blank predictions distinctly, keep them in the expected denominator, and require an explicit choice to save an incomplete result. A rejected import leaves the previous evidence unchanged. Show counts and at most five example problems in source order.

**Done** when shuffled rows align exactly, an identical resubmission is idempotent, a different suite or score rule requires a fresh comparison and an unreadable file cannot replace valid evidence. Unknown IDs must not reveal whether they belong to the test set.

**Checks** — `sources`, `evaluation_suites`, `business_report_metadata`. Add a four-case round trip with shuffled, duplicated, blank, omitted and foreign rows.

<a id="b3"></a>
## B3 · Score the incumbent with the same business rules

**Start** with `src/workbench/business_evaluation.py`, `business_scoring.py` and `learnability_probe.py`. Reuse verified scoring behavior and scope. Keep the local importer separate from trusted trainer receipts.

**Build** aligned per-case outcomes and a summary. Preserve exact classification and the selected structured-field policy. Keep unsupported or subjective tasks pending review. Indicate observed coverage, missing, malformed and unscorable outputs. Only count an externally reported failure or truncation as known when evidence supports it. Unknown generation metadata stays unknown. Do not infer an EOS token or invent a successful model run.

**Done** when two correct, one wrong and one missing answer give 2/4 and 3/4 returned, irrespective of row order. Verify changing the rule invalidates old comparisons. Prevent imported outputs from entering final acceptance, a training receipt or an automatic label rewrite.

**Checks** — `business_evaluation`, `business_scoring`, `evaluation_diagnostics`, `final_business_evaluation`, `learnability_probe`. Add a reference comparison against the same supported scoring rule.

<a id="b4"></a>
## B4 · Present the choice and workload costs

**Start** with `ui/views/07_Data_Intake.py` around fixed suites and the learnability probe, `scripts/data_intake.py`, `src/workbench/cost_summary.py`. Isolate new presentation logic in a component.

**Build** export, import preview, explicit save and reopen actions for B1–B3 in the task and equivalent CLI entry points. Show the existing process, no-baseline state, optional zero-shot probe and later candidate as separately labeled evidence. Compare cost over one user-selected workload and period. Separate measured time, estimated consumption, review and rework time, and one-off setup. Show missing inputs. Keep existing per-run cost summaries intact.

**Done** when a user with no local weights can evaluate a rule, see where it fails and continue or stop. Re-run the example ID rule on the twelve example rows as an illustration. Separately test multiple, absent and new-format IDs against explicit expectations. No return-on-investment claim from incomplete costs. Verify display-only mode and CLI output.

**Checks** — `learnability_probe_ui`, `business_evaluation_cli`, `cost_summary`, `intake_display_readonly_ui`. Add UI and CLI round trips.

<a id="b5"></a>
## B5 · Persist a first decision with reasons

**Start** with `src/workbench/task_spec_projection.py`, `iterations.py` and the B4 result. Keep pre-training decisions separate from iteration adoption and frozen acceptance terms.

**Build** save and reopen for four outcomes: keep current process, improve data, revise the prompt or rule, or run a small training trial. Permit an explicit insufficient-evidence outcome with a missing item and next check. Store a reason, current evidence reference, intended improvement, unacceptable regression and available cost assumptions, each with appropriate unknown states. Show a draft of success criteria before spending compute. Require no fabricated baseline or arbitrary default threshold.

**Done** when an adequate rule yields a durable stop decision without starting a worker, a gap leads to the existing training preparation, and a stale mapping or score rule cannot silently reuse the previous decision. Reloading must not trigger training, freeze final criteria or duplicate the entry. Test decisions through the service, UI and CLI.

**Checks** — `task_spec_projection`, `iterations`, `acceptance`, `workbench_training_ui`. Add decision persistence and stale-state tests.
