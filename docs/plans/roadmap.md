# TuneSmith product roadmap

**Decision for the next 90 days** — Help small teams decide whether to fine-tune, whether the new model improved the work, and whether to adopt that specific version. Keep local post-training as the execution path. A defensible decision to keep the current process or collect better data is a useful outcome.

[Development queue](development-plan.md) · [Independent acceptance](acceptance.md) · [Pilot worksheet](pilot.md) · [Long-term product goal](north-star.md)

This roadmap translates the existing north star into the next four delivery phases. Day ranges are planning estimates from kickoff for a small team. The engineering work and human trials have separate completion criteria. The 20 engineering tickets have passed [independent review](acceptance.md#independent-final-review). Human validation remains open.

## Who should try it first

Start with an application developer who can run Python, owns repeated business records, has access to someone who can verify answers, and lacks a dedicated ML engineer. The decision owner needs to know whether the new approach saves review time without increasing costly errors.

Test two repeatable task shapes first, routing a request into a known category and extracting a verifiable value. Recruit across teams and data sources. Use a few open-response cases to test the limits of manual review. Keep the implementation general. A team with no usable supervision, a changing knowledge lookup problem or an already sufficient rule should get a useful diagnosis before spending compute.

### Why prioritize decisions

[LlamaFactory](https://github.com/hiyouga/LlamaFactory) already offers a broad graphical training workflow. [Unsloth Studio](https://unsloth.ai/docs/new/studio) supports local training and export, and [Data Recipes](https://unsloth.ai/docs/new/studio/data-recipe) supports visual data preparation and previews. [MLflow](https://mlflow.org/docs/latest/genai/eval-monitor/comparing-evaluation-runs/) offers paired run comparisons. These products establish overlap. They do not establish demand for TuneSmith.

The hypothesis to test is that people will return for help catching unusable inputs, avoiding unnecessary runs and defending an adoption decision to a colleague. Compare the full workflow with what the team already does, including setup, data repair, inference, review and rework at the same workload. Record time and severe mistakes separately. One training electricity estimate cannot establish savings.

## Starting point

| Existing path | Keep | Improve next |
|---|---|---|
| Task overview and goal-based intake | Real previews, optional analysis agent, pairing, blind or manual verification, versioned partitions and tokenizer checks | Check which fields exist when a prediction is made. Make the keyless path easy to find. |
| Local SFT and LoRA workbench | Frozen development cases, base/parent/candidate comparisons, evidence-bound iteration and separate final testing | Compare the team's existing process before investing in training. Surface newly introduced errors. |
| Training Lab, Data Wizard and model tools | Direct access for prepared data, SFT/DPO/GRPO, experiments, registry, model trials and corrections | Preserve task identity across pages. Route corrections through review without exposing held-out cases. |
| Examples, history and export | Read-only public evidence, local HF and GGUF handoff, separate format checks | Keep examples prominent for first visits. Put real work first on return. State exactly which artifact was checked. |

The [agent design](task-spec-and-agent-adaptation-design.md) assigns deterministic checks to services, suggestions to the agent and business decisions to the user. Reuse the existing records and derive task views from them. Preserve the separation between [development comparison and final acceptance](../business-evaluation.md).

### Evidence behind the priorities

1. **Late information can make a task look solvable.** In a synthetic keyless task, an operator left a closure action in the input while predicting at first contact. With simulated human confirmations, using just that late field passed two pairing rounds and five blind questions, then reached partitioning. Removing it exposed conflicts in all eight sample rows. This shows a possible error, not its prevalence. [Reproduction and counterexamples](delivery/01-inputs.md#fixture).
2. **Training can be unnecessary.** A format rule chosen after seeing the sample, `GD-[0-9]{3}`, recovered the expected ID on 12 of 12 [example rows](../../data/custom/examples/extraction_id_full.csv). Validate on unseen formats, duplicates and missing IDs before adopting it. The existing [zero-shot probe](../../src/workbench/learnability_probe.py) compares with a majority class, which answers a different question.
3. **Returning to a task is expensive.** In the reviewed one-task local session the resume button began about 1,656 px down a 1440 × 900 page and 3,706 px down a 390 × 844 page. The [task card](../../ui/components/task_state.py) reflects preparation. Local evaluation pages default to domain records while verified business comparisons live in the task.
4. **Evidence is still mostly technical.** The [scenario matrix](../validation/scenario-matrix-latest.json) reports 53 expected outcomes, including expected blocks. The [handoff experiment](../validation/complete-output-handoff-2026-10-22.md) recorded 8/8 for adapter, merged HF and GGUF on only two synthetic groups, with all eight base outputs truncated. The [earlier trial log](../validation/user-trial-log.md) is developer calibration. These establish neither customer benefit nor independent completion.

## Target experience

| User question | Primary action | What remains visible |
|---|---|---|
| What can I bring? | Start from my table or inspect a complete example | Local model requirements and whether this instance can execute |
| What will the model actually see? | Confirm the decision moment, available columns, target and grouping | One representative case, one risky case and the effect of removing a suspect field |
| Is training worth a trial? | Compare the current rule, prompt or workflow on fixed development cases | Costly failures, missing evidence, review cost and a draft of the minimum worthwhile change |
| What changed? | Inspect regressions before gains | Corrected, newly wrong, still wrong, failed or truncated cases and independent group counts |
| Can we use this version? | Record a reasoned decision and, when appropriate, run separate final acceptance | Candidate decision, final outcome and actual artifact verification as distinct facts |
| What do I do next time? | Resume the task or review a fresh batch of corrections | The last verified result, any blocking issue and one relevant next action |

Example result card, with illustrative numbers only:

> **Routing · round two needs review**
>
> 100 fixed development questions from 72 customers. Correct answers rose from 81 to 86.
> Nine errors were fixed and four were introduced. Two new errors concern complaints that require human review. Final testing has not run.
>
> **Review these two complaints** · Inspect other changes · Record decision

## Delivery phases

| Time from kickoff | Engineering deliverable | Human validation target | If the evidence falls short |
|---|---|---|---|
| [Days 1–14](delivery/01-inputs.md) | Confirm prediction inputs, check model capacity before launch, surface keyless analysis and resume | Observe the first three people on the original build before switching. Record first errors and help requests. | Fix incorrect approvals first. Keep external validation pending if participants are unavailable. |
| [Days 15–35](delivery/02-baselines.md) | Import current-process outputs, compare on frozen development cases and save a first decision | Reach six participants from at least three teams. Aim for four independently correct first decisions. Exercise both stopping and trial training. | Find the first barrier. If most teams already have an adequate solution, identify errors with greater business cost before adding algorithms. |
| [Days 36–60](delivery/03-evidence.md) | Resume the right run, compare paired changes, review corrections and qualify final evidence | Reach ten registered tasks. Aim for three suitable real tasks with paired results, a regression review and a recorded rationale. | Too few suitable tasks call for revisiting the cohort. Misread results call for a better report. |
| [Days 61–90](delivery/04-handoff.md) | Verify one actual handoff path and support repeat use | Aim for six independently correct decisions out of ten, two teams returning unprompted, and one real final acceptance attempt with its outcome recorded. Review any serious false approval before expanding. | If diagnosis gets reuse, prioritize it. If handoff blocks reuse, focus on one runtime. If neither reuse nor saved effort appears, revisit the target task. |

Recruit from the first week. Keep working on independent engineering tickets when recruitment lags. The sample sizes are pilot decision aids. Record raw counts and reasons, and avoid population claims. A synthetic branch exercise can document coverage only.

## Measures and scope

Keep the long-term measure of task coverage and independent end-to-end completion. Add **independently correct first decisions / registered first tasks** as an earlier signal. An independent business reviewer checks the user's evidence and reasoning. Count setup failures, help and abandonment in the denominator. Track eligible training, paired comparisons, acceptance attempts, passes, adoption and team reuse separately to detect excessive stopping. The [pilot worksheet](pilot.md) defines the denominators.

| Deferred expansion | Signal to reconsider |
|---|---|
| DPO or GRPO inside the guided journey | At least two teams repeatedly hit a concrete SFT limitation and have reviewable preference pairs or rewards. |
| More models or formats | Two teams encounter the same compatibility barrier, or the selected delivery format fails to reproduce a result. |
| New industry templates or automated grading | A judgment recurs across teams and can be expressed as testable examples and counterexamples. Validate grading with business reviewers. |
| Multi-GPU product workflows, hosted inference or enterprise administration | Document specific blocked reuse and evaluate an existing integration first. A change to the product boundary needs a separate decision. |

At the end of the pilot, expand to adjacent tasks only if the team sees independent decisions, credible improvements and reuse. Test willingness to pay with a budget owner after establishing repeat value. Pricing remains open.
