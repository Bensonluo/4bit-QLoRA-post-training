# Independent-use pilot worksheet

[Roadmap](roadmap.md) · [Engineering acceptance](acceptance.md)

**Status** — Template only. No participant results have been entered. The pilot owner keeps completed copies locally outside the repository. Only share approved, de-identified aggregate findings. No raw records, model outputs, customer names, contact details, secrets or internal identifiers belong here.

## Enrollment and method

Start recruiting in week one. Register one first real task per participant before observing results. Aim for ten participants across at least three small teams, approximately five routing or classification tasks, three extraction tasks and two open-response boundary cases. Record excluded tasks and the reason for exclusion. An internal rehearsal is separate from this group.

1. Before the session, ask the business reviewer to state the actual decision time, available inputs, grouping, acceptable errors and current method. Record a reference judgment or the conditions that would change it. Keep this independent of the operator.
2. Ask the operator to use a business dataset to decide whether the current process deserves a change and show the evidence they would take to their team. Start timing at setup. Observe without coaching. Normal in-product guidance is allowed.
3. At the first request for help, record the step, elapsed time and category. Offer help so the trial can continue. Mark later milestones assisted. A decision reached independently before later help remains independent.
4. Obtain a business review of the reasoning and result against the original criteria. Review the same workload under the previous process. Schedule a check at day 14 or the next normal business cycle. Record whether the team had already returned with a new batch before prompting.

Product entry points for the session: the local workbench opens on 任务总览 to resume a task and read its next action; the task workflow, correction review and delivery handoff are on 目标与数据; an exported model can be tried on 模型试用. The CLI equivalents remain documented in [Agent setup](../agent-setup.md). Earlier validation records are preserved unchanged.

## Private observation sheet

| Field | Entry |
|---|---|
| Anonymous participant / team, build, date, workload period | |
| Task shape and current method, training eligibility decided before the trial | |
| Available fields, late information, independent unit and review standard | |
| Existing cost per equal workload, minutes spent on review, costly errors | |
| Minimum worthwhile change and unacceptable regression | |
| Time from setup to first decision, first assistance step, exit if any | |
| Decision and evidence, missing fact and recheck for insufficient evidence | |
| Independent business review and reason, any critical mistake | |
| Development cases and groups, fixed and newly introduced errors, incomplete outputs | |
| Final attempt, pass, artifact checked, actual adoption, each separately | |
| Follow-up due, returned unprompted, next workload and support effort | |

For each observed step record elapsed time and one of independent, assisted, abandoned, pending or inapplicable. Steps are installation, first upload, field choice, data verification, initial decision, comparison, final acceptance and handoff. Record actual failures even if a later retry succeeds.

## Report counts and denominators

| Measure | Counting rule |
|---|---|
| Independently correct first decision | Count registered first tasks with a reasoned independent decision confirmed by the reviewer. Divide by registered first tasks, including setup failures and exits. Report pending reviews separately. A justified stop or request for evidence may qualify. |
| Training completion | Report eligible tasks reaching a comparable development report over pre-identified trial-eligible tasks. Account for changes in eligibility. |
| Final outcome | Give separate counts for candidate selection, attempts, passes, insufficient evidence, verified delivery and actual use. Report attempts over eligible tasks and passes over attempts. |
| Reuse | Count distinct teams returning voluntarily with a new batch over teams whose observation period ended. Report pending follow-ups separately. |
| Work and cost | Compare the same workload and time horizon. Report median time to first decision with the number observed, first intervention counts, review minutes and severe errors per 100 cases. Unknown costs stay unknown. |
| Serious false approvals | Count decisions treated as successful despite unavailable inputs, contaminated holdouts, incompatible evidence or an unverified artifact. Each requires review and cannot count toward the numerator. |

At three, six and ten participants report build versions and raw counts. Do not pool repeated tasks as other people or compare different builds as a controlled trial. Return to the [phase criteria](roadmap.md) for continuation or scope changes. An owner may explore paid support with the budget holder only after documenting real reuse and value.
