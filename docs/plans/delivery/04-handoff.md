# Phase D · Verify delivery and repeat use

[Queue and shared rules](../development-plan.md) · [Review cases](../acceptance.md) · [Pilot worksheet](../pilot.md)

Keep the existing local model handoff boundary. The engineer can implement and test these changes offline. A business owner supplies actual adoption and reuse evidence.

<a id="d1"></a>
## D1 · Make the handoff say what was verified

**Start** with `src/workbench/model_export.py`, `acceptance.py`, `registry_link.py`, `ui/views/07_Data_Intake.py` and `04_Registry.py`. Reuse verified receipts.

**Build** a compact handoff summary for the selected version with distinct lines for development decision, independent acceptance of the tested model, and validation of the exported artifact. Show the applicable task, data version, method, case and group counts, limitations and the next check. Allow a clearly identified trial export before acceptance. Keep final test content out of the portable summary.

**Done** when a passed adapter never certifies an untested merged or quantized file, a different artifact cannot reuse a receipt, an incomplete evaluation remains visible and old exports with missing evidence stay readable. Check no registry alias or deployment changes occur on review.

**Checks** — `model_export`, `registry_link`, `registry_local_merged_ui`, `acceptance_record_identity`, `gguf_report_identity`.

<a id="d2"></a>
## D2 · Recheck one actual delivery format

**Start** with `src/workbench/gguf_evaluation.py`, `business_evaluation.py`, `scripts/data_intake.py` and the [existing local handoff evidence](../../validation/complete-output-handoff-2026-10-22.md). Reuse the existing development comparison and receipt checks. Avoid a second exporter or serving system.

**Build** a way to select the exact artifact, inspect runtime readiness, run the available same-case development check and reopen the resulting evidence from D1. Choose the pilot's most-used runtime when known. For offline development use the existing GGUF path. Keep unavailable tools, changed files, timeouts, partial outputs and incompatible protocols distinct. Do not automatically install tools, download weights or run an external service.

**Done** when a controlled fixture demonstrates a match, divergence, truncation and mismatched identity. If authorized local weights and runtime are available, verify one real converted artifact and record the tested configuration and case counts. Otherwise record the real-runtime check as pending and retain a working synthetic test. The GGUF check remains development evidence and cannot inherit final approval.

**Checks** — `gguf_evaluation`, `gguf_report_identity`, `gguf_export`, `model_export`, `business_evaluation_cli`.

<a id="d3"></a>
## D3 · Rehearse a second batch and prepare review

**Start** with A6's local milestones, B5 decisions, C6 revisions, D1–D2 verification and the [independent checklist](../acceptance.md).

**Build** a repeatable offline integration scenario. An operator creates a task, compares an existing approach, records a decision, prepares a candidate if needed, returns after a restart, reviews a new correction batch, confirms the next version and reads the handoff. Include a second task that ends with a well-supported decision to keep the incumbent. Use the current page names in quick start and trial guidance. Preserve the earlier validation records.

**Done** when both scenarios survive reopening, identity checks still protect frozen cases and the receipt ledger links to the changes and evidence by ticket. Summarize untested devices, missing runtime checks, unresolved findings and actual pilot counts or pending status. A repeatable scripted scenario cannot fill a real pilot row. The reviewer makes the final call.

**Checks** — `product_journey`, `iteration_execution_integration`, `home_journey_progress_ui`, `readme_alignment` plus the [cross-phase regression set](../acceptance.md#regression).
