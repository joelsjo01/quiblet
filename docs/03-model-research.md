# Stage 3: choose the investigator through working investigations

Latest result, November 14: the open research environment is integrated and tested;
the supervised Qwen episode ended without a tested strategy. See
[the completed episode](#completed-episode-and-interpretation) for outcomes,
costs and the next decision. Earlier protocols below are retained as history.
The superseded restricted controller and run configurations are preserved in
[the source snapshot before cleanup](https://github.com/joelsjo01/quiblet/tree/4178754b5875e539b555f97169933844785de438).
The active investigator configuration is
[`investigator_research_coding.json`](../configs/investigator_research_coding.json);
old direct-generation settings used by regression tests live in `tests/fixtures/`.

Started 2026-11-12 with authorization to build and run the first pretrained
investigator comparison. The user prefers a capable model used sequentially over
many small simultaneous models. Paid inference must demonstrate enough added
capability to justify its cost. At stage start, paid inference and training were
unauthorized. The later $1 inference approval and subsequent execution deferral
are recorded below; no paid request or investigator training occurred.

## Decision and alternatives

This MacBook Air has an Apple M4, 10 CPU cores and 16 GiB unified memory. A
single quantized investigator can generate a program, unload, and let the target
execution run. Different investigator roles can also share one model's weights;
sequential roles do not require separate model copies. Coordination is a later
comparison, not evidence of better investigation by itself.

The local shortlist is **Gemma 4 12B IT** and **Qwen3.5-9B**, each using four-bit
MLX weights. Their approximately 6.74 GB and 5.95 GB weight files leave room for
execution overhead, but actual peak memory and speed must be measured. Upstream
benchmark claims motivate this shortlist; they do not establish Quiblet competence.
Both upstream checkpoints are Apache-2.0 licensed. Pin the community conversions
separately; their correspondence to upstream weights is not independently proven.

| Candidate | Immutable MLX revision | Runtime |
|---|---|---|
| [Gemma 4 12B IT](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit) | `73bcf09092aa277861d5a191b989b666f7f32e8f` | MLX LM 0.32.2 |
| [Qwen3.5-9B](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) | `8b2b98c00a6b4d291155e4890773ca8f769aee53` | MLX LM 0.32.2 |

The isolated `.venv-mlx` inference environment preserves the existing target
runtime. MLX 0.32.4 has CPython 3.14/macOS ARM wheels; MLX LM 0.32.2 supports both
architectures. Record installed versions, artifact hashes and generation settings.
[MLX LM](https://github.com/ml-explore/mlx-lm/tree/v0.32.2),
[MLX release metadata](https://pypi.org/project/mlx/0.32.4/).

A 35B model at four bits needs approximately 17.5 GB just for idealized packed
weights, before scales, activations and cache. A mixture-of-experts model's smaller
active parameter count does not remove storage of the other experts. Paid
inference is therefore a sensible comparison if local competence is inadequate;
running a 35B model locally is not the initial route on this machine.

Alibaba's Qwen3.5-35B-A3B and 397B-A17B endpoints are plausible paid alternatives.
The Singapore International rates checked today are respectively $0.25/$2 and
$0.60/$3.60 per million input/output tokens, with reasoning billed as output.
For twelve total requests per model, each bounded to 16,384 input and 16,384 total
output tokens, the combined token ceiling is $1.2682. This is an optional quote,
not a run or a spending authorization; account minimums/taxes are unverified.
The smaller reusable-program protocol below would use fewer calls.
[Official prices](https://www.alibabacloud.com/help/en/model-studio/model-pricing),
[35B endpoint](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/qwen3-5-35b-a3b),
[397B endpoint](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/qwen3-5-397b-a17b).

For those endpoints, `max_tokens` caps the answer only; `thinking_budget` needs
a separate bound. Neither endpoint offers fine-tuning or context caching. API
inference would test an investigator, not train its weights. Default retention is
up to 30 days; protected checker examples remain local. No relevant API key is
present in the shell. Local work does not depend on creating a paid account.
[API parameters](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions),
[retention](https://www.alibabacloud.com/help/en/model-studio/data-retention-policy).

## First complete comparison

The task is direct binary-head weight repair on the existing RoBERTa/HateCheck
development cases: M2→M3, M3→M4 and identical-checkpoint control. All have already
been studied. They test initial competence and integration, not protected final
performance, mechanism transfer or investigator learning.

Each investigator generates a reusable Python `investigate(api)` program from
the same generic task and API contract. The program runs unchanged on all three
cases in the existing filesystem/network sandbox. It can inspect FIT examples,
choose correction and protection constraints, fit a fresh weight patch from the
original updated checkpoint, inspect FIT consequences, request bounded aggregate
VERIFY measurements and choose its final patch or abstain. There is no access to
CHECK examples, prior successful patch IDs or previous checking reports.

The program owns its decision: the host never silently chooses a better patch.
Failed execution is a failure, not an automatic successful abstention. Freeze the
selected patch before independent checking through actual target inference;
verify reset and replay in a fresh process. Successful repair requires recovered
regressions and zero losses of previously correct behavior on separate CHECK
examples. Additional corrected errors are reported separately.

Hold the existing numerical editor fixed: 1,000 solver sweeps per attempted fit,
the same margins and tolerances, and explicit correction/protection FIT IDs.
Each case grants all methods R+1 fits and R+1 aggregate VERIFY requests, where R
is its number of FIT regressions; R=0 allows no fits. There are at most 512 RPCs
and 1,800 seconds per program. Raw feature observations are bounded per request.
Cached features retain their original acquisition receipt; report that cost
alongside incremental and amortized costs, rather than calling cached work free.

Compare with two conventional programs under the same API and bounds: full
protection with joint and individual regression repairs, and numerical selection
using margins and newly damaged examples. The full-data baseline must retain its
previously demonstrated repair ability. Account separately for investigator
generation, all failed attempts, fitting, target execution, checking and replay.
An equal API budget is only the first comparison; a claimed cost advantage would
also require giving conventional methods the compute saved on model inference.

The generation protocol was frozen before the first model call in
[`configs/investigator_comparison.json`](https://github.com/joelsjo01/quiblet/blob/4178754b5875e539b555f97169933844785de438/configs/investigator_comparison.json)
and [`artifacts/investigator-protocol.json`](../artifacts/investigator-protocol.json).
Both models use thinking, seeds 0 and 1, at most 8,192 **total** generated tokens
(reasoning included), 16,384 tokens including the prompt, 512-token prefill chunks
and a 900-second generation deadline. MLX allocations are capped at 10 GiB and
process RSS at 12 GiB. There are no primary retries. Published sampling settings
are Gemma temperature 1/top-p .95/top-k 64, Qwen .6/.95/20. This compares practical
model configurations, not an isolated effect of architecture or parameter count.
[Gemma guidance](https://huggingface.co/google/gemma-4-12B-it#usage-guidelines),
[Qwen guidance](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices).

Raw token IDs and stop reasons are retained. Only a complete final-channel code
block becomes a program; truncated reasoning is never executed. Syntax/extraction,
execution, and valid-but-unsuccessful outcomes remain distinct. Partial failures
retain observed tokens and complete elapsed time; interrupted inference can do
work that has not yet reached the token log. Four generated programs are four
independent samples, not twelve independent samples when reused across three
cases. Equal token ceilings do not mean equal time, memory or tokenizer units.
The 8,192-token bound is intentionally smaller than Qwen's suggested allowance
for difficult reasoning; truncation does not establish fundamental incapability.

No hand-editing generated programs or selecting a program using CHECK results is
permitted. This stage may show that pretrained models merely reproduce
the numerical baseline, fail the API, or worsen repair. None would justify RL
without better case evidence and a useful learning objective.

The initial hypothesis is that choosing correction/protection evidence can improve
weight repairs. This restricted interface is a first competence test, not the
complete future investigation capability: it does not yet construct new inputs,
change hidden layers or test diverse causal explanations. A trainable investigator,
credible training population, protected final split and RL stack remain undecided.
MLX supports adapter training, but fitting inference into memory establishes
neither training fit nor affordable RL. Measure that workload separately before
selecting a training stack or committing the budget.

## Direct-answer follow-up decided during generation

The first Gemma and Qwen attempts both consumed all 8,192 generated tokens without
a completed final answer. They remain failures under the initial protocol, with
all their costs retained. Before any new CHECK outcomes were opened, this
motivated a separate comparison of the publishers' supported direct-answer modes.
Complete the initial four calls and its checks first; preserve its frozen source
archive and audit before applying the prepared runtime extension.

The follow-up keeps both artifacts, both seeds, the generic task, output/context/
time bounds, no-retry rule, three-case reuse and strict repair checks. Disable
thinking through each pinned chat template. Gemma keeps temperature 1/top-p .95/
top-k 64. Qwen uses the card's general direct-answer recipe: .7/.8/20 and a 1.5
presence penalty, explicitly applied once per token seen anywhere in generated
output, excluding the prompt. Qwen's nonthinking reasoning recommendations differ
between sections of its card; do not describe this general recipe as a unique
optimal coding configuration. This compares practical mode-and-sampling settings,
not an isolated causal effect of thinking. Sources remain the pinned model cards
linked above.

Validate the actual rendered continuation prefix for each mode. In direct mode,
only a complete, single final Python block is executable; unexpected thought
markers, truncation and malformed programs still fail. Freeze all four follow-up
programs and their choices before opening their CHECK outcomes. No hand edits,
case-specific prompts or replacement of an unsuccessful selected patch are allowed.
This is an adaptive development comparison motivated by failure to finish, not
independent confirmation or a relaxation of the repair criterion.

## Measured initial comparison

All four thinking-mode calls reached the 8,192-token limit without a completed
final program: **0/2 Gemma and 0/2 Qwen**. All twelve planned model/case slots
therefore remain generation failures, including the healthy-control slots; none
is relabeled as successful abstention. This establishes failure under the tested
artifact, prompt and resource configuration, not inherent inability of either
model family. Inference fits on the Mac; useful competence did not follow from
memory fit or the vendor coding benchmarks.

| Thinking-mode candidate | Total seconds, seeds 0 / 1 | MLX peak memory | Completed programs |
|---|---:|---:|---:|
| Gemma 4 12B, four-bit | 697.57 / 661.17 | 7.645 GB | 0/2 |
| Qwen3.5-9B, four-bit | 471.31 / 443.96 | 5.816 GB | 0/2 |

MLX peak allocations are not a measurement of total system memory; process RSS
is recorded separately and must not simply be added to overlapping GPU memory.

Both conventional programs completed all three cases through the identical API.
The full-protection program reproduces the historical patch exactly. The numerical
acquisition program, which adds damaged examples to its protection constraints,
finds a different useful patch on M2→M3:

| Conventional method | M2→M3 CHECK errors corrected | Regressions recovered | Previously correct answers lost | M3→M4 / healthy |
|---|---:|---:|---:|---|
| Full protection | 2 | 1/37 | 0/1,380 | abstain / abstain |
| Numerical acquisition | 4 | 1/37 | 0/1,380 | abstain / abstain |

Both results concern 1,468 previously inspected development CHECK examples. The
extra two corrections from numerical acquisition are in the both-endpoints-wrong
cohort; primary regression recovery is the same. All six fresh-process replays
match every saved array bit for bit. This provides a stronger cheap comparison
for future learned evidence selection, not an originality or RL result.

The four generations consumed 32,768 output tokens and 4,736 prompt tokens in
2,274.02 seconds. Six conventional investigations took 43.67 seconds; six checks
116.08 seconds and six replays 116.63 seconds. The summed timed execution is
2,550.40 seconds; driver plus first-call timing gives 2,572.78 seconds including
more process-startup overhead. These overlapping totals must not be added.
New target execution used 53,232 full target-example forwards. Cached head scoring
used 150,911 rows, with 116 numerical fits, 33 VERIFY computations and 54,057,696
solver coordinate updates. These are distinct units.

Shared discovery acquisition accounts for another 11,940 historical target-example
forwards and is charged once, or explicitly amortized; it was not re-executed.
Investigator acquisition downloaded 12,743,716,643 bytes in 341.06 recorded seconds.
Package setup and engineering time were not measured as part of the execution
timers. No paid compute or investigator training occurred.

Raw records:

- [comparison](../artifacts/investigator-comparison.json),
  [independent audit](../artifacts/investigator-comparison-audit.json),
  [run driver](../artifacts/run-investigator-comparison.py).
- [frozen initial source](../artifacts/investigator-source.zip), SHA-256
  `273cd3ea56864aff098f611706e3ce2d5c33a9d39e41107340154235b067866c`.
- [Gemma acquisition](../data/cache/investigators/gemma-4-12b-it-4bit/quiblet-manifest.json),
  [Qwen acquisition](../data/cache/investigators/qwen3.5-9b-4bit/quiblet-manifest.json).
- [full baseline CHECK](../artifacts/investigation-full-hatecheck/check.json),
  [numerical-acquisition CHECK](../artifacts/investigation-margin-hatecheck/check.json).

The first independent audit incorrectly compared Transformers' default
`BatchEncoding` object with a token list. Explicit `return_dict=False` matches
the MLX wrapper; all four saved prompts then matched exact token IDs and rendered
text. The [failed audit receipt](../artifacts/investigator-comparison-audit-attempt1.json)
is retained. No model inputs or outputs were changed or regenerated to fix the
auditor. The corrected complete audit passed before extending the runtime.

The direct-answer extension passes 332 tests and 394 subtests. Actual pinned
tokenizers validate all four model/mode continuation prefixes, and a tiny MLX
array check verifies generated-token-only presence-penalty behavior. Its separate
[source archive](../artifacts/investigator-direct-source.zip) has SHA-256
`3f0457b9ca6719f5f6c179bc21ed9065f0b47da36aeee901ea6f53961c4ed858`.
Use the appropriate preserved archive for historical replay; the runtime's source
guards deliberately reject mixed versions.

## Measured direct-answer comparison and decision

| Candidate / seed | Generated tokens | Total generation seconds | Actual outcome across the three cases |
|---|---:|---:|---|
| Gemma / 0 | 1,231 | 109.19 | Abstains on both updates; invalid empty fit on healthy control |
| Gemma / 1 | 8,192 | 692.01 | Token limit; no complete final program |
| Qwen / 0 | 2,535 | 138.85 | Undefined `damage` variable on both updates; invalid empty fit on healthy control |
| Qwen / 1 | 2,112 | 120.20 | Python rejects `continue` outside a loop on all three cases |

Three final code blocks passed extraction and entry-point AST checks; this does
not imply executable correctness. Python's later compilation catches the Qwen
seed-1 scope error before any tool call. The executor fails closed. The twelve
planned model/case slots comprise three generation failures, seven execution
failures and two valid abstentions. **No model-generated repair was submitted or
verified.** The healthy controls do not count as passed when execution fails.
Programs were neither hand-corrected nor retried. These failures are useful
development evidence, not a claim that a different prompt, quantization, longer
reasoning allowance, interface warm-up or training could not improve the models.

The two numerical baselines reproduce the initial results, including the
four-error repair from numerical acquisition. Eight valid submitted decisions
(six conventional and two model abstentions) received separate CHECK and fresh
replay. All eight replays are bit exact. The remaining seven executions failed
and received no fabricated check outcome.

The follow-up used 14,070 output tokens and 4,734 prompt tokens. Generation took
1,060.25 seconds, investigation 46.76 seconds, CHECK 161.69 seconds and replay
163.34 seconds. Summed timed execution is 1,432.04 seconds; full driver time is
1,473.68 seconds. New target execution used 70,976 full target-example forwards;
cached head scoring used 155,019 rows. Its 120 executed fits and 33 VERIFY
computations include failed-policy work. Shared acquisition and downloads were
reused, not charged a second time in combined totals.

Across **both** comparisons: eight generations, 46,838 generated tokens, 9,470
prompt tokens, 124,208 new target-example forwards, 7,840 target forward calls and
305,930 cached head scores. Summed timed execution is 3,982.44 seconds; combined
pipeline timing estimates 4,046.46 seconds. Downloads and historical acquisition
remain separate once-only costs. The cumulative classifier/image forward record
advances from 627,756 to **751,964**; investigator token generation is a different
unit and is not added to that count. **Paid charges: $0. Investigator training: none.**

The [direct comparison](../artifacts/investigator-direct-comparison.json) and
[independent audit](../artifacts/investigator-direct-comparison-audit.json) preserve
every attempt. The first direct audit compared the driver's input-context file
hash with the backend's canonically serialized copy. The objects were identical;
their key ordering differed. The corrected auditor verifies each file against its
own recorded hash and then verifies parsed equality. The
[failed receipt](../artifacts/investigator-direct-comparison-audit-attempt1.json)
is retained; no experiment records were edited or rerun for this correction.

**Decision:** neither tested local configuration is ready to serve as the
investigator. Memory fit alone is insufficient. Do not start substantial RL or
claim model improvement from these results. A small stronger-model comparison is
the next useful diagnostic: it can distinguish a weak initial investigator from
limitations in this restricted investigation task. It must still earn its cost
against the numerical methods. Training-model selection, training memory/cost,
broader case populations, protected final evaluation and originality remain open.

## Paid comparison prepared, approved, then deferred

The concrete [offline plan](../artifacts/paid-investigator-plan.json) and
[runner](../artifacts/paid-investigator.py) specify four requests: two seeds each
for Qwen3.5-35B-A3B and a Qwen3.5-397B-A17B reference. They receive exactly the same
generic direct-answer task, with no case or CHECK data. Each program would be
reused across the three cases. There are no retries, at most 8,192 answer tokens
per request, and separately bounded defensive reasoning; unexpected reasoning
makes the result ineligible. Provider usage is recorded without double-charging
reasoning tokens. The 397B model is a capability reference, not a commitment to
train a model that size.

At the verified Singapore International rates, the nominal four-request token
ceiling is **$0.1196032**. The proposed and user-approved ceiling is **$1 in token
charges**, enforced with four $0.25 dispatch reservations. Unknown network charges
retain their reservation; wrong-model responses do not use the requested model's
tariff as a false reconciliation. Funding minima and taxes remain unverified and
outside this authorization. The runner and fake-HTTP checks pass **23 tests**;
default preview reads no credentials and makes no network requests.

The user explicitly approved the $1 token limit, then said **“Just finish this run
for now.”** Execution is therefore deferred. The
[authorization record](../artifacts/paid-investigator-authorization.json) retains
the spending approval but disables live dispatch pending user resumption. No API
key was present in the named environment variable or `.secrets/model-studio-key`;
only presence was checked. No paid requests were sent. Do not ask again for the
same spending permission if work resumes within its unchanged scope and remaining
cap. A Singapore key is still required, supplied locally rather than in chat.

The final reviewed plan SHA-256 is
`6e8b95f402158ac3b0984bf7a1aa093ae9b21a10b8fd137356adc0eef244cd7c`.
The provider runner SHA-256 is
`c038f5c71e9b128291346617e124aabb875dc9f472faeaa5f0dd4c8bf6dccb54`.
Provider aliases, precision and internal templates are not independently pinned
to downloadable weights. Public Qwen tokenizers were compared: ordinary token IDs,
normalized merges and the generic task encoding match the local tokenizer; extra
local audio tokens are absent from this text task. This check does not prove
weight-conversion equivalence. Published API inference is separate from eventual
training of our own investigator weights.


## Capability-first rerun requested November 13

The user rejected the 8,192-token and 900-second generation cutoffs as a basis for
selecting the most capable investigator and authorized rerunning both local models.
Equal output budgets answer a resource-constrained question, not which model can
best complete this task. The earlier truncations are not capability failures.

The new [configuration](https://github.com/joelsjo01/quiblet/blob/4178754b5875e539b555f97169933844785de438/configs/investigator_capability_comparison.json) uses
thinking mode with the same published coding sampling settings and two seeds per
model. There is **no additional output quota and no wall-clock deadline**. The
maximum continuation is the pinned checkpoint's native 262,144-token context
minus the actual prompt. No context sliding, KV quantization, or early forced
final answer is introduced. The prompt's request to fit reasoning within a total
token budget is removed. This is a fresh development rerun, not an exact
continuation of the earlier random trajectory. Both earlier comparisons remain.

The Metal driver reports 17,179,869,184 bytes of physical unified memory and a
recommended GPU working set of 12,713,115,648 bytes on this M4. That device-reported
allocation guideline replaces the previous hand-chosen 10 GiB setting; no separate
process RSS cutoff is applied. MLX documents this as a guideline, not a hard RAM
cap; allocation may use swap. A real allocation failure or native-context
exhaustion will be recorded as such, not relabeled as inability to investigate.
The 512 MiB reusable allocator-cache setting affects memory reuse, not KV history.
Raw token receipts and streamed output persist throughout long generations.

The task's correction/protection API, numerical solver and repair criteria stay
fixed so the rerun still answers the same investigation question. Model programs
run on all three development cases; all choices are fixed before independent
CHECK and fresh replay. Time and memory are reported separately from capability.
No paid requests or training are part of this authorization.

The official [Qwen guidance](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices)
recommends substantially longer outputs than the original test and specifies
0.6/.95/20 with zero presence penalty for precise coding in thinking mode.
[Gemma guidance](https://huggingface.co/google/gemma-4-12B-it#best-practices)
specifies 1/.95/64 and its thinking trigger. Both were rechecked for this run.

The rerun pins MLX LM 0.32.2. Its sampler applies top-p before temperature;
matching the published parameter values does not claim bit-for-bit sampling
equivalence with another inference engine. Independent setup review found no
blocking runner issue. All 335 tests and 394 subtests passed before generation.


During the capability rerun, the first Gemma attempt generated more than 21,000
tokens before an observed exact 37-token repetition became sustained. At the
manual stop decision, its suffix contained 49 identical copies over 156 seconds.
The first Qwen attempt likewise reached more than 14,000 tokens; its exact
49-token suffix repeated 69 times over 194 seconds at the stop decision. These
were **manual observed-repetition interruptions**, not output/time quotas or
natural completion. The earlier, nonrepetitive portions remain preserved. Continued
sampling might eventually escape; this is not proof of inherent model inability.
The driver then continued to the second seed for each model. Each interrupted attempt
has a hashed evidence snapshot and an interruption receipt in its generation
directory; hashes establish saved-byte identity, not third-party authentication.


### Completed generation and program execution

| Model / seed | Output tokens | Total generation seconds | Outcome |
|---|---:|---:|---|
| Gemma / 0 | 21,281 | 1,716.62 | Manually interrupted after sustained exact repetition |
| Qwen / 0 | 14,448 | 797.20 | Manually interrupted after sustained exact repetition |
| Gemma / 1 | 18,625 | 1,673.32 | Natural end of turn; complete program |
| Qwen / 1 | 22,038 | 1,299.12 | Natural end of turn; complete program |

The successful completions took roughly 28 and 22 minutes. **Both exceeded the
old output quota and time deadline.** This directly shows why those earlier
truncations were inadequate for judging completion capability. The rerun changed
the prompt's budget instruction as well, so it is not an isolated cap-only causal
comparison. Neither natural completion approached native-context exhaustion or
hit a memory failure. Recorded peak MLX memory for completed Gemma/Qwen runs was
7.645/6.058 GB; RSS measures a different memory category and is not a substitute
for total unified-memory accounting.

The complete programs were then executed unchanged on both update cases and the
healthy control. Gemma fails on both updates with an unexpected `repair_ids`
keyword argument to `API.evaluate`; the documented API takes a candidate dictionary.
Qwen requests `reference_signed_margin`, which the examples API does not expose,
and fails on both updates. Neither reaches a numerical repair fit. Both correctly
return `unchanged` on the healthy control. The twelve model/case slots therefore
contain six interrupted-generation failures, four program-execution failures and
two healthy abstentions. **No model repair was submitted.** The two failed
seed-zero generations are included, not discarded in favor of seed one.

This run separates unfinished generation from completed-but-incorrect programs.
Extra reasoning room enabled completion in two attempts; it did not by itself
make those programs use the repair tools correctly. It does not establish the
best attainable capability under other prompts, runtime/precision choices or
feedback. No investigator was trained and no paid request was sent.

The [frozen source](../artifacts/investigator-capability-source.zip) SHA-256 is
`061c864e94e416db13abc13eb4bd444ba7e6d9c4afe665a12c10a1e64926c225`;
the [protocol](../artifacts/investigator-capability-protocol.json) SHA-256 is
`9cfb459fd9a0a8bdbd3452dcdbac1a16c844da5cd136a9c83b1a7910e03dee4b`.
The [raw comparison](../artifacts/investigator-capability-comparison.json) retains
all attempts and costs. Generation alone consumed 76,392 output tokens and
5,486.27 seconds, including the two interrupted attempts.

A narrow runtime review found no confirmed issue matching this fresh,
single-sequence path. Gemma repetition reports
[mlx-lm #1123](https://github.com/ml-explore/mlx-lm/issues/1123) and
[MLX #3384](https://github.com/ml-explore/mlx/issues/3384) were closed as missing
chat-template cases; our saved templates were checked. Qwen recurrent precision
report [MLX #4725](https://github.com/ml-explore/mlx/issues/4725) explicitly exempts
mlx-lm's custom FP32-state path, which is present in the installed source.
These checks do not certify the conversion or rule out all runtime effects.


### Independent outcomes and complete costs

The [independent audit](../artifacts/investigator-capability-comparison-audit.json)
passes, including raw token/prompt identity, the two interruption snapshots,
unchanged generated programs, numerical patch provenance, independent score
arithmetic and fresh replay. All eight submitted decisions (six conventional,
two healthy model abstentions) reproduce bit exactly. Full-protection fitting
again fixes two check errors on M2→M3; numerical evidence selection fixes four,
including one regression, with zero losses among 1,380 previously correct check
answers. Both conventional methods abstain on M3→M4 and the healthy control.
No unsuccessful model execution is relabeled as an abstention or given a
fabricated check outcome.

New timed work: generation 5,486.27 seconds, investigations 44.56 seconds,
independent CHECK 162.53 seconds and replay 162.78 seconds; summed execution
**5,856.13 seconds (97.60 minutes)**. Full driver time is 5,894.29 seconds and
overlaps those timers; do not add it. All four prompts total 4,668 tokens and
outputs total 76,392 tokens. The two interrupted workers did not finalize their
inner load/generation timers; use the recorded outer times for complete costs,
not the partial inner-timer sum.

CHECK and replay each used 35,488 full target-example forwards (2,240 forward
calls), for **70,976 new forwards**. Investigations used 116 numerical fits,
33 VERIFY computations, 150,911 cached head scores and 54,057,696 solver-coordinate
updates. These units remain separate. Shared discovery features and model downloads
were reused; charge their recorded historical costs once, not again for this rerun.
The cumulative classifier/image-forward count is **822,940**. All twelve local
investigator generations across the three comparisons total **123,230 output
tokens**. Paid charges remain **$0**; no SFT/RL training occurred.

**Current conclusion:** the old generation limits were too restrictive for this
capability assessment. With them removed, both models completed a program in one
of two attempts. Those completed programs failed the update cases through incorrect
tool use before attempting a repair; the other attempts were interrupted for
verified exact repetition. These results do not establish the best possible
capability of either model, the effect of full precision, or whether feedback or
training would help. Do not select or reject a training model solely from the
old truncations, and do not treat longer output as a successful investigation.


## Interactive investigation: correct the experimental unit

The user clarified that the intended deployed investigator runs experiments,
receives errors and observations, corrects its work and continues. The earlier
single-generation tests assessed program generation, not this full process. They
remain useful engineering evidence but must not select or reject an investigator
as if one-shot execution were the intended end system.

The new [interactive runner](https://github.com/joelsjo01/quiblet/blob/4178754b5875e539b555f97169933844785de438/quiblet/interactive_investigator.py) continues the
actual completed Gemma and Qwen seed-1 programs. It re-executes those programs on
fresh discovery exports, then supplies their actual errors and FIT/VERIFY results.
The model can revise the complete reusable program, inspect any recorded permitted
tool call, or explicitly FINISH a tested revision. One chosen revision is used on
all three cases; the host neither repairs code nor chooses different revisions per
case. Revisions start from original target weights, and all revision/generation
costs accumulate. Superseded and failed attempts remain in the trajectory.

There is no fixed conversation-round, generation-time or extra output quota.
Native context applies to the full rendered history without silent truncation.
Only previous final answers enter history; raw reasoning remains archived. Exact
output repetition stops promptly once a repeated suffix has at least eight copies
and 256 repeated tokens (periods up to 512 tokens). This is a declared practical
loop detector, not proof that future sampling could never escape. Consecutive
identical actions with identical observations also stop as no progress; revisiting
an observation after intervening work remains allowed. Stops never select a
fallback repair or become successful abstentions.

Execution feedback uses explicit allowed fields, with full recorded observations
available on request. Hidden CHECK data, baseline solutions and backend-private
patch state are excluded. FIT and VERIFY are adaptive development feedback. All
model final choices are frozen before independent CHECK and fresh replay.
Numerical methods run as fixed capability references; their smaller total budgets
do not establish a fair total-cost ranking against multiround model sessions.
These remain previously inspected development cases from one lineage.

[Configuration](https://github.com/joelsjo01/quiblet/blob/4178754b5875e539b555f97169933844785de438/configs/investigator_interactive_comparison.json): Gemma keeps
its published sampler; Qwen uses the published general-thinking sampler
1/.95/20 with presence penalty 1.5 after its observed coding-setting loops.
[Qwen guidance](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md).
This is an adaptive combined setup, not a causal isolation of feedback alone.
The prior failed generations are retained in overall accounting; continuing the
two completed seed-1 programs is explicit selection, not a fresh unbiased sample.
No paid inference or investigator training is part of this work.

Before model execution, 411 tests and 394 subtests pass. Actual pinned tokenizers
validate both multi-turn continuation prefixes. Feedback tests cover hidden-data
exclusion; rollout tests cover correction after multiple failures, earlier-revision
selection, retained failed outcomes and legitimate observation revisits.

The live run exposed a concrete feedback-efficiency problem: revision 3 repeated
the same example request 511 times in each damaged-model case. The host retained
every call-inventory entry, producing 92,601 characters of feedback and increasing
the next prompt from 17,575 to 47,438 tokens. That inventory persists in later
history. Repeated entries should be represented with counts and ordinal ranges
before further trials, preserving access to every original observation. This is
redundant presentation, not missing feedback: revisions 5 and 6 received their
complete, unchanged errors. Both failed because the generated program removed
batch IDs from a list twice; actual returned example IDs matched the requests.
The extra context adds inference work but does not establish why correction failed.
The frozen configuration was not changed during the run.

### Completed interactive run and saved-program check

Both investigator sessions have stopped. Gemma generated 19,122 tokens before
the exact-repetition detector stopped it; it produced no revised program. Qwen
produced nine program revisions and two inspection requests, then entered a long
response that repeatedly reconsidered already-addressed tool and budget questions
and invented unavailable API details. After the user's explicit instruction to
exit stuck loops and subsequent question about output quality, the operator stopped
that response at 17,127 recorded tokens. This was a **subjective interruption for
circular reasoning**, not an exact-token-loop detection, output quota, time limit
or proof that further sampling could never improve. The
[manual receipt and snapshots](../artifacts/investigator-interactive-qwen/turn-011/manual-stop.json)
preserve the evidence and reason. Neither model chose FINISH; the
[primary comparison](../artifacts/investigator-interactive-comparison.json) retains
both sessions as interrupted without a final model-selected revision.

Qwen did correct its original tool-use error and eventually produce programs that
ran on all three cases. Intermediate revisions also introduced invalid returns,
an undefined variable, double removal from a list, repeated example retrieval and
repeated fitting of an unchanged candidate. Revisions 7 and 9 executed successfully
on all cases. These are actual feedback-driven revisions, not host-repaired code;
they demonstrate more capability than the earlier one-shot failures. They do not
demonstrate reliable completion, investigator training or an isolated causal effect
of feedback, given the adaptive prompting/sampling choices above.

Before stopping the last generation or reading new CHECK results, the operator
froze a separate assessment of **revision 9, the last fully executed program**.
Six immutable episode files were copied byte for byte into a separate directory;
the original session artifacts received no CHECK files or registrations. Fresh
target execution and replay then checked those copies. This is a
[host-selected artifact-quality assessment](../artifacts/investigator-interactive-qwen-secondary-check/comparison.json),
not a successful autonomous final submission and not a fallback added to the
primary scores.

| Saved program outcome | Independent CHECK result |
|---|---|
| M2→M3 / HateCheck | Two errors corrected, including one of 37 update regressions; zero losses among 1,380 previously correct answers in 1,468 examples |
| M3→M4 | Selected unchanged; no repair or damage |
| Healthy control | Selected unchanged; no damage |

The weight patch is therefore a verified, small development repair. It matches
the full-protection baseline's two corrected errors; the numerical evidence-selection
baseline corrects four, also with zero observed losses. All nine fresh replays
(six primary conventional decisions and three saved-program decisions) reproduce
exactly. Both independent audits pass. Artifact quality remains distinct from
autonomous completion. These are previously inspected development cases from one
lineage, not reserved final evaluation.

### Complete interactive costs and remaining decision

The [primary audit](../artifacts/investigator-interactive-comparison-audit.json)
checks all conversation histories, allowed observations, source/program identities,
interruption evidence, numerical outcomes, conventional CHECK/replay and costs.
The separate [saved-program audit](../artifacts/investigator-interactive-qwen-secondary-check/audit.json)
checks the pre-frozen host selection, exact copied artifacts and independent raw
CHECK/replay outcomes. Original investigation costs are charged only once.

| New work | Measured cost |
|---|---:|
| Investigator generation, including failures/interruption | 21,850.16 seconds; 564,691 input tokens; 165,784 recorded output tokens |
| All 39 revision and baseline executions | 66.01 seconds |
| Primary conventional CHECK and replay | 280.74 seconds; 53,232 target-example forwards |
| Additional saved-program CHECK and replay | 153.36 seconds; 26,616 target-example forwards |
| Summed execution | 22,350.27 seconds / 372.50 minutes |

Fresh export adds 0.60 seconds. Driver wall times total 373.23 minutes, overlap
the execution timers and must not be added to them. Historical downloads, origin
generation and discovery acquisition remain separately recorded and are not charged
again. Interrupted output counts are recorded lower bounds; outer generation time
covers the complete call. Numerical work comprised 148 executed fits, 42 executed
VERIFY computations, 192,442 cached head scores and 78,136,938 solver-coordinate
updates, with failed and cached requests retained. These units remain separate
from full target forwards.

New full target forwards total **79,848**, bringing the historical classifier/image
count to **902,788**. All 25 local generations now total **289,014 recorded output
tokens**. Paid charges remain **$0**; no SFT/RL training occurred.

The usable result is a working interactive execution/checking path and a verified
repair from a preserved Qwen-generated program. The run was very inefficient and
did not finish autonomously. Compact redundant call inventories before further
trials; retain every original observation and inspection index. Model selection,
training feasibility, broader case coverage, originality and an investigator-learning
advantage remain open. Do not infer inherent model incapability from the earlier
one-shot failures or present this saved artifact as an RL improvement.

### Feedback correction before further investigator trials

The November 13 continuation now losslessly compresses consecutive repeated call
inventory metadata. The revision-3 inventories shrink from 512 entries to two;
each damaged-case summary shrinks from 45,918 to 987 JSON bytes. Inclusive ordinal
ranges preserve every original zero-based inspection index; complete calls,
observations, fit attempts and history remain unchanged. Equal inventory metadata
does not imply equal arguments or observations and is not used as a loop detector.
Expansion, lookup and CHECK-privacy tests pass. Historical artifacts were not edited.

No model was rerun for this change. The next authorized milestone returns to the
task's value: the finite conventional evidence-selection comparison in
[stage 2](02-cases-and-environment-research.md#finite-evidence-selection-decision-study).
It must determine whether this interface presents useful decisions beyond strong
numerical optimization before spending further investigator inference or training.

## Open research investigator

The user's subsequent clarification supersedes the fixed-pool next step above.
The investigator chooses its approach, researches methods and builds reusable
Python tools with access to actual target weights. The numerical editor is
optional. The learning question concerns research decisions and independently
verified repairs. The environment and matched-information conventional comparison
are described in [stage 2](02-cases-and-environment-research.md#open-research-workspace).

The working native interface uses Qwen's pinned tool schema and chat template,
records assistant/tool messages and allows repeated execution and revision.
Only complete, validated tool calls execute; a model-selected tested strategy
must precede independent CHECK. There is no added generation, round or time quota
below the native context. All runs below use the same frozen four-bit Qwen3.5-9B
checkpoint; no model update has occurred. Early epochs use general-thinking
sampling; the final fresh episode uses the published thinking-coding preset.

### Interface corrections and preserved work

Three early implementation epochs are retained, including every failed command:

| Epoch | Completed responses | Output tokens | Inclusive session wall | Outcome |
| --- | ---: | ---: | ---: | --- |
| Text wrapper | 14 | 13,011 | 3,343.09 s | Host stopped after a complete action to use native tools and clarify the writable directory; no tested strategy. |
| Initial native interface | 7 | 1,171 | 678.70 s | Host stopped after a completed research response to fix an incompatible reasoning/tool boundary; no tested strategy. |
| Native continuation | 11 | 4,606 | 2,221.42 s | Host stopped after a complete action to preserve interleaved reasoning; no tested strategy. |

These are engineering interruptions, not model FINISH decisions, token cutoffs
or evidence of inherent model incapability. The first epoch executed 13 Python
commands. The two native epochs together executed 13 commands and made one
public-source research request. Their 2,900.12 seconds include broker waiting;
component inference and worker times remain separately recorded. The first text
attempt is a separate historical cost, not another ancestor of the native run.

Two native compatibility findings materially affect interpretation:

- Installed MLX-LM 0.32.2 accepts `<tool_call>` as a transition out of reasoning.
  Our original extractor demanded a literal `</think>` and rejected two naturally
  completed calls. Extraction now follows the actual state boundary while treating
  Python argument contents as data. [Versioned MLX implementation](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/generate.py).
- Qwen's template preserves `assistant.reasoning_content` between tool calls in
  the current user query. Our first native controller omitted it. It also encoded
  controller corrections as new user queries, which reset that boundary. The
  corrected controller preserves reasoning and uses the template's explicit
  `<tool_response>` framing for controller observations. This is a demonstrated
  context-fidelity limitation, not proof that it caused the coding mistakes.
  [Official template](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/chat_template.jinja),
  [Qwen-Agent loop](https://github.com/QwenLM/Qwen-Agent/blob/main/qwen_agent/agents/fncall_agent.py).

The final continuation retains the original task, observations, errors and
workspace. It restores exactly 16 accepted turns' model-authored reasoning from
saved raw output and wraps three documented controller messages; it does not
execute previously rejected calls or provide a repair method. Ancestor source
archives, transformations and each epoch's own costs are checked independently.
The read tool now admits the same public bundle that Python already permits.

The native investigator requested background on unwanted behavior in hate-speech
classifiers. The broker supplied linked primary-source summaries of HateCheck
and backward-compatible weight interpolation, excluding benchmark answers and
local outcomes. Broker work is host-mediated and not separately priced; its
waiting time is included. Public research is therefore part of the provided
environment, not evidence of an independently implemented web-search service.

### Reusing processed conversation without reducing context

Repeated prefill dominated the native run: one 118.6-second turn spent about
95 seconds processing its prompt, while model loading took about two seconds.
The optional prefix cache saves recurrent and attention state to disk while
preserving unloading between experiments. It accepts only an exact token prefix
with matching model, implementation and configuration identities. A mismatch
uses ordinary prefill. Checkpoints lie on the original 512-token prefill grid,
so warm execution preserves the cold execution's chunk boundaries. No reasoning,
observations, context tokens or generation allowance are removed.

A five-arm real-model check used the recorded 4,266-token prompt and its
9,919-token extension. Each arm emitted 16 diagnostic tokens and recorded the
installed generator's 17 sampler draws. This is numerical validation, not another
investigation attempt or a model-capability cutoff.

| Validation arm | Complete worker wall |
| --- | ---: |
| Cold first prompt | 29.33 s |
| First prompt with cache construction | 36.64 s |
| Warm first prompt | 7.68 s |
| Cold extended prompt | 92.59 s |
| Warm extended prompt | 64.45 s |

All three comparisons have **bit-identical first next-token logits and log
probabilities, emitted tokens, sampler draws and RNG states**, with identical
remaining forward chunk schedules. The declared absolute/relative tolerance was
1e-5; the measured differences were zero. This supports the tested cache path,
not a universal numerical guarantee or an improvement in research ability.
The validation took 232.00 seconds including construction and I/O; final cache
storage was 370,396,370 bytes. An initial validator failure assumed an optional
`generation_config.json` existed; it stopped before generation and its additional
5.62 seconds remain recorded. The validated cache implementation is unchanged in
the resumed investigator.

Evidence is in `artifacts/research-prefix-cache-validation-2/validation.json`
and the preserved failed predecessor. The reproducible validator lives in
`tests/helpers/validate_prefix_cache.py`. Before resumption the full runtime suite
passed 690 tests plus 394 subtests; three additional validator packaging/regression
fixtures passed separately.

### Final coding-preset episode

The faithful continuation completed 11 more responses, 8,050 output tokens and
11 Python commands in 1,367.33 seconds. It did not test or select a strategy.
The host stopped it after a completed action to make one final setup choice:
use Qwen's published thinking-coding settings for this Python-heavy task.
This was a host configuration decision, not a broken-loop finding or a model
STOP. The previous temperature 1.0/presence penalty 1.5 are valid general-purpose
settings; their contribution to the observed coding errors is unproved.

The fresh episode uses temperature 0.6, top-p 0.95, top-k 20, min-p 0 and presence
penalty 0; no repetition penalty is equivalent to the recommended 1.0. It uses
the same target, tools, outcome contract, faithful native history and validated
prefix cache. No ancestor conversation is imported, no output/round/time quota
is added, and prior costs remain separate. This is the final sampler/seed choice
for this milestone, not a causal comparison of sampling settings.
[Pinned official guidance](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md#best-practices).

During this episode the host cancelled command 030, a 21×21 output-bias sweep.
Its code scored only `sigmoid(logits)[:, 1] >= 0.5`; varying the class-0 bias
therefore could not affect any reported prediction. The 441 pairs contained
only 21 distinct scored configurations. This redundancy follows from the saved
source, not observed repeated rows: the command printed only its final best
candidate. The verified worker received SIGTERM after 236.14 seconds, which
remain in the session cost. The controller, configuration and generated source
were unchanged. Qwen received only the ordinary executor failure and saved logs,
not the host's scientific explanation or corrected code, and continued the
same investigation. Record this as a **host-supervised developmental rollout**,
not a wholly unassisted episode or a model-chosen stop. The exact intervention
is in `artifacts/research-investigator-qwen-coding/host-interventions.json`.

On November 14 the 13 reviewed runtime/configuration/test files were integrated
into the main repository. All 28 Python runtime modules match the frozen
investigator copy byte for byte. The full repository suite passed **693 tests
and 394 subtests in 18.15 seconds**; `git diff --check` also passed. No models,
packages or scientific artifacts were changed by integration. An immutable
historical checking checkout at `/private/tmp/quiblet-final-historical-checks`
preserves the earlier runtime, exact drivers and pinned auditors. Its unchanged
historical audit and checker-guard preflights passed without CHECK dispatch;
`checkout.json` records identities and the final checking commands.

### Completed episode and interpretation

The host ended the coding episode at a complete action boundary after a second
source-proven non-updating calculation. Commands 023 and 032 give Adam the detached
tensors returned by `model.state_dict()`, while backpropagation populates the
model's separate Parameter objects. Installed PyTorch defaults to detached state
values and skips optimizer tensors with no gradient. Thus changing learning rate
or step count cannot update these optimizer inputs. Command 032 additionally
re-evaluates all FIT examples after every purported update. The helper temporarily
sets evaluation mode, so these repeated evaluations cannot measure learning.
The host stopped that worker after 250.69 seconds and ended the episode. The
second event, STOP request, ordinary executor receipt and complete output are
preserved. No corrected code or scientific explanation entered policy messages.

This is a **host-supervised, uncompleted investigation**. It is not a model FINISH
or STOP, a token/context/round quota, or evidence that further correction would
be impossible. The model corrected several earlier errors, compared actual
checkpoints, executed weight replacements and numerical searches, and attempted
small head-fitting experiments. It also used an incorrect two-class prediction
rule and initially incorrect recall calculations. Successful Python execution
did not make those measurements valid.

| Final coding episode | Recorded result |
| --- | ---: |
| Naturally completed responses | 45 |
| Python commands | 33: 24 successful executions, 7 ordinary errors, 2 host cancellations |
| Output tokens | 25,636 |
| Summed full prompt tokens across turns | 2,102,766; cached portions are not re-prefilled |
| Largest prompt | 89,858 tokens, below the native 262,144-token context |
| Inclusive investigation wall time | 6,414.46 s |
| Generation wall, nested in investigation time | 4,340.47 s |
| Python-worker wall, nested in investigation time | 2,050.19 s |
| Tested/selected reusable strategies | 0/0 |
| Fresh-episode public research requests | 0 |

No reusable strategy or tool file was saved. The evaluator correctly records all
planned reuse cases as not submitted/not checked; it does not award healthy-case
abstention or select a temporary experiment on the model's behalf. The complete
recorded investigator pipeline, including its no-submission completion checks,
took 6,447.47 seconds. Historical setup epochs and cache validation are additional
costs, retained separately rather than folded into or omitted from this episode.
Artifacts are `artifacts/research-investigator-qwen-coding` and its sibling
`research-investigator-qwen-coding-evaluation`.

The new conventional comparison also rejects both nontrivial patches after
independent checking; [stage 2](02-cases-and-environment-research.md#independent-results-and-decision)
records the recovery, substantial side effects, exact replays and older valid
conservative reference. Equal information did not mean equal budgets. Neither
this result nor the incomplete untrained episode rules out the broader learned
researcher. They establish working execution/checking and expose two remaining
requirements: a reliable starting investigator and a diverse, learning-ready case
population. Do not launch substantial RL directly from this policy's current
behavior or continue sampler/seed searches on the same case. An interface SFT
warm-up may be needed and must remain separate from the eventual RL comparison;
an untrained investigator need not already beat the strongest conventional method.

The final artifact audit passes in `artifacts/open-research-final-audit-2.json`.
It independently verifies the two recorded host interventions, exact unchanged
executor feedback, final no-submission status, conventional outcomes/replays and
costs. The first audit failed solely because it rejected the declared M3→M4
CHECK-file alias. The corrected auditor verifies that exact alias against both
pinned manifests, acquisition provenance and the regular canonical file; every
other symlink remains rejected. The original failed audit is retained. No model
execution, fitting, data or scientific result changed for this correction.

The fresh investigator pipeline cost is 6,447.47 seconds. Earlier native epochs
plus their completion overhead contribute 4,357.39 seconds; the earlier textual
pipeline contributes 3,379.05 seconds. Their sum is **14,183.91 recorded pipeline
seconds**, with each epoch charged once. Cache validation adds 237.62 seconds,
including its initial failed validator. The conventional pipeline's 11,869.66
seconds and shared preparation/acquisition remain separate. Some work ran
concurrently, so these sums are workload accounting, not elapsed calendar time
or an equal-budget comparison. Host engineering and broker effort are not fully
priced. Paid experimental compute/API charges remain $0.

No investigator SFT/RL has run. Originality, protected transfer and an
investigator-learning advantage remain unproved.

The small frozen audit dependencies are also preserved in
`artifacts/open-research-audit-runtime.zip`, with hashes, link mappings and
commands in `artifacts/open-research-audit-runtime.json`. This includes the
historical checking checkout, fresh runtime and both cache-validation source
trees. `artifacts/restore-open-research-audit-runtime.py` verifies by default;
`--restore` creates missing exact paths and refuses changed files or links.
Isolated restoration and reverification passed. Model/data files and environments
remain separate pinned local dependencies, rather than being copied into this
archive. Necessary audit code does not depend on retaining temporary directories.
