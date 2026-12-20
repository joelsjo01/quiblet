# How Quiblet got here

These are the findings from the development runs that shaped the current product. The old workspaces, checkpoints produced by those runs, logs and per-question outputs were deleted in the November 2026 cleanup. The numbers below came from the recorded results before deletion. Reproducing those exact runs would require their original artifacts.

## Conventional software earned its place

On a RoBERTa update, a numerical method that protected the classification margins of previously correct examples recovered 3 of 37 regressions, corrected two additional errors and kept all 1,380 previously correct answers. On another update it chose to leave the weights alone. On Waterbirds, a different candidate corrected 149 errors and introduced 12. A better total score can hide real damage.

This narrowed the research question. A useful investigator should find a better repair, choose a valuable experiment or recognize when to leave healthy weights alone. Picking from a fixed menu of patches was too narrow to test that ability. The current investigator gets Python, the actual weights and room to invent a method. Weight blending, full rollback and leaving the update alone provide conventional comparisons.

## One investigator and a persistent workspace

Six solo Qwen attempts and six Ornith attempts ended without a selected strategy. Some runs diagnosed a problem and corrected their Python. Repeated shape errors and long reasoning loops often prevented them from reaching a tested repair.

In a matched eight-hour MiMo comparison, the solo model measured 56 regressions and 219 gains in about 35 minutes. The role-based team took 3 hours 48 minutes to reach the same counts. Neither submitted a repair. One helper tried five weight changes and returned none to its lead. One hint resolved an immediate coding error, after which the model got stuck comparing incompatible arrays. Those results came from a single exposed case.

We kept a single owner for the investigation. Scripts, notes and command output survive across turns. Bonsai can inspect a traceback, edit the same file and try again. Older output can leave the prompt while the original remains available. On the 16 GB development Mac, investigator inference and target experiments run sequentially. Managing attention-cache memory and retaining useful context let long reasoning continue within the device limit.

## What Bonsai actually achieved

| Development case | What happened | What the independent check found |
| --- | --- | --- |
| RoBERTa, first update | Bonsai submitted a reusable training strategy after starting from the raw checkpoints. | Recovered 27 of 37 regressions and broke 9 previously correct answers. |
| RoBERTa, second update | The same frozen strategy ran on a second update. | Recovered all 15 regressions and broke 14 previously correct answers. It also edited the unchanged control. |
| Llama 3.2 3B math update | In 25 hours Bonsai saved two candidate patches. The development checker crashed on a scoring type mismatch. The run ended without a submission. | After the checker was corrected, a separate follow-up tested both saved patches. Each recovered all 10 regressions on 48 unseen questions. The first broke 3 previously correct answers and the second broke 2. Both lost the two newly learned answers. |

![On the twelve Llama questions whose verdict changed during fine-tuning, the patch recovered ten losses and erased both gains.](repair-example.svg)

On the Llama set, the original scored **9/24 on math and 13/24 on instructions**. The fine-tune scored **10/24 and 4/24**. One additional math answer gave little evidence of a useful net gain. Treating that pair as a proven math improvement would have made the whole repair claim weak. None of these Bonsai results established a selective repair that met its declared preservation rule.

## What changed in the experiment

1. **Qualify the case first.** Define useful adaptation and the suspected regression, then measure both on separate examples. An inconclusive comparison can disqualify a pair before an investigator spends a day on it.
2. **Give repair runs the first public measurements.** Inspect grades the two checkpoints under the same settings. Bonsai gets the public practice counts and can read individual changed answers. Blind starts remain available to measure unaided discovery.
3. **Keep experimentation flexible.** Bonsai can adjust the practice sample or response length and design its own tests. The final questions, scoring rules and generation settings are fixed before the investigation.
4. **Require a decision and replay it.** Bonsai selects an exact tested strategy. A separate process checks its weight patch on unseen questions, counts lost gains and new errors, and repeats the check from clean weights. A saved candidate and a submitted repair are recorded separately.

## What remains open

Two local supervised Qwen updates completed in 22.73 minutes with 10.31 GiB peak MLX allocation and successful save/reload checks. The pilot showed no useful investigator improvement. No research RL run has been completed. The next result worth measuring is whether Bonsai can preserve a meaningful gain on a qualified real target and beat a conventional repair under comparable conditions. Generalization requires additional checkpoint lineages and failure families.

The Llama case came from MergeBench. Work on executable ML research and weight editing also informed the choice to let the investigator author experiments and test its own interventions. [MergeBench](https://arxiv.org/abs/2505.10833) · [AIDE](https://arxiv.org/abs/2502.13138) · [Weight-space programming experiments](https://github.com/RikiyaT/lm_understand-logs)
