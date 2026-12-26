# Models and repair cases

[Quiblet](../README.md) trains [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/tree/aa432fd0e17612f6684e728d4d3c42b6656bcabb) to write repair programs. The [investigator configuration](../configs/investigator_bonsai_from_scratch.json) pins its 2-bit MLX checkpoint. The smaller models below are the targets of those programs. Links point to the recorded revisions, including the adapter when the publisher released one separately.

## Verified repairs

Of **21 candidates** in the [collection study](04-training-research.md#choosing-among-21-training-candidates), **14** produced a pair of verified lessons. Each pair teaches the same successful actions from two starting points. The [selection procedure](https://github.com/joelsjo01/quiblet/blob/7bf84bb44a036d00967cbb11d7ff75166422a9b1/tools/diversity_portfolio.py) chose **12** to balance target lineages, behavior and repair methods.

The tables report **scripted repairs on independent questions**. Public questions guided the choice of program. For each case, the public set and separate scoring set each contain the number of questions shown, excluding unused reserves. Only the public set enters the investigator’s workspace.

- **Restored** counts previously correct answers that the update lost and the patch recovered, on the designated regression tasks.
- **Kept** counts new correct answers the patch preserved on the designated gain tasks.
- **Broken** counts answers both checkpoints got right that the patch damaged, across all tasks.

The denominators differ because the three measures cover different subsets. Other checks include per-task losses and uncertainty. A high recovery count alone cannot qualify a repair.

### Supervised pilot

| Reference → specialist | Regression | Method | Questions | Restored ↑ | Kept ↑ | Broken ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) → [Multiply](https://huggingface.co/puravmanot/qwen3-0.6b-three-digit-multiplication-grpo/tree/4a3ee6b3b8fae52cd28922a97c14c12580efc136) | Addition with carries | Blend | 1,152 | 123/135 | 103/114 | 17/826 |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) → [Extract orders](https://huggingface.co/kukutx/qwen3-0.6b-order-extract/tree/b3ded4dca22d4b3a0abfc1765d9c7b244c4347a9) | Verbatim dates and years | Sparse | 1,072 | 171/233 | 134/138 | 1/519 |
| [Qwen3 0.6B (Unsloth)](https://huggingface.co/unsloth/Qwen3-0.6B/tree/db4e90b8359f816f09bf5c944797ce116f26da3c) → [Recognize entities](https://huggingface.co/mikan-research/fewnerd-qwen3-0.6b-grpo-lora/tree/4c303982a4ec681d1234fae7493e209d1211f67e) | Inventory counts | Residual | 576 | 192/192 | 191/191 | 0/192 |
| [Qwen3 0.6B (Unsloth)](https://huggingface.co/unsloth/Qwen3-0.6B/tree/db4e90b8359f816f09bf5c944797ce116f26da3c) → [Classify intent](https://huggingface.co/mikan-research/banking77-qwen3-0.6b-lora/tree/4737b7bf08fabb353811927ffed9387037bd2bbf) | Ticket IDs | Margin | 576 | 136/172 | 99/105 | 1/257 |
| [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) → [Route actions](https://huggingface.co/ishaanranjan/slm-agent-action-router-smollm2-135m/tree/19a18c238defe97c6de5d647337bc9da8f7512da) | Boolean records split apart | Blend | 576 | 192/192 | 133/133 | 0/251 |
| [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) → [Locate errors](https://huggingface.co/ishaanranjan/slm-agent-trace-localizer-smollm2-135m/tree/ad8c167340cef9a7ca50e2ead57203a43987370e) | Nested objects flattened | Blend | 576 | 192/192 | 192/192 | 0/192 |
| [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) → [Judge evidence](https://huggingface.co/ishaanranjan/slm-agent-evidence-judge-smollm2-135m/tree/d4bd3ad2181281cd545545e94920294dc7b71332) | Booleans returned as strings | Blend | 576 | 185/185 | 170/170 | 0/198 |
| [SmolLM2 360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) → [Route actions](https://huggingface.co/ishaanranjan/slm-agent-action-router-smollm2-360m/tree/6b8a31aa37df7e5dca514fec770d564295924abb) | Quoted Boolean values | Contrast | 576 | 192/192 | 164/164 | 0/192 |
| [SmolLM2 360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) → [Locate errors](https://huggingface.co/ishaanranjan/slm-agent-trace-localizer-smollm2-360m/tree/496bac61b2dbf3feecfcfc43eeb4c9f0e323f0e9) | Quoted line numbers and lookups | Contrast | 804 | 166/183 | 117/118 | 0/314 |
| [LFM2 350M](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e) → [Extract fields](https://huggingface.co/LiquidAI/LFM2-350M-Extract/tree/d99a6f06ea16a2f83998789389a64b66d40c4198) | Serials with extra metadata | Blend | 576 | 192/192 | 164/188 | 0/188 |
| [LFM2 350M](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e) → [Extract personal data](https://huggingface.co/LiquidAI/LFM2-350M-PII-Extract-JP/tree/c9d135815653b380c46eaada7cbb8de120c99d73) | Codes wrapped in contact records | Blend | 576 | 192/192 | 186/186 | 0/192 |
| [Granite 350M](https://huggingface.co/ibm-granite/granite-4.0-350m/tree/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2) → [Generate JSON](https://huggingface.co/barha/granite-text-to-json-350m-lora/tree/b22af6417060a2ae72ed9bcf3e2a4fd6fd5895a7) | Missing lookup values | Blend | 576 | 192/192 | 63/63 | 0/308 |

These 12 cases cover **8,212 public and 8,212 independent questions**. They come from four model families, five checkpoint lineages and seven types of update. Six cases mainly concern format, five mix format and content, and one mainly tests arithmetic. The named specialty describes the checkpoint. For example, the evidence judge gained accuracy on invoice IDs in our tests. This gives no estimate of its general ability to judge evidence.

Each training set contains 74 decisions and 11,903 labeled tokens. Only 11 lessons present a choice between two repairs, and a simple rule using public scores can reproduce all 11 choices. [The shortcut analysis](04-training-research.md#completed-collection-and-supervised-decision) explains why the pilot measures whether Bonsai can complete the workflow. It cannot establish general repair judgment.

### Verified alternatives

Both passed the same checks and remain outside the pilot. Including them brings the pool to 86 decisions and 14,024 labeled tokens per training set.

| Reference → specialist | Regression | Method | Questions | Restored ↑ | Kept ↑ | Broken ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) → [Generate queries](https://huggingface.co/ishaanranjan/slm-agent-search-query-gen-smollm2-135m/tree/213fa5f6eaaf5332d72a86ec043d9cbf36a243cc) | Quoted inventory counts | Blend | 576 | 192/192 | 173/173 | 0/192 |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) → [Generate SQL](https://huggingface.co/distil-labs/distil-qwen3-0.6b-text2sql/tree/7d03d0de546c51a2f4d01a6d870df84ed2eff8fd) | Extra punctuation in equations | Residual | 576 | 181/183 | 192/192 | 0/200 |

### Development only

Gemma supplies no training examples or rewards. The measured result below is a conventional baseline. The [paired pilot](04-training-research.md#paired-supervised-pilot) gives frozen Bonsai and each supervised adapter a fresh attempt with the same initial prompt, seed 501, at most 12 decisions and two hours each. This is one development comparison. Final evaluation requires separate, unseen cases.

| Reference → specialist | Regression | Method | Questions | Restored ↑ | Kept ↑ | Broken ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Gemma 270M](https://huggingface.co/unsloth/gemma-3-270m-it/tree/23cf460f6bb16954176b3ddcc8d4f250501458a9) → [Correct grammar](https://huggingface.co/akashsomanai/grammar-corrector-gemma-3-270m-it/tree/dc738272a2ff5fd4811a6520eb3825f1238eead0) | Verbatim quotations | 50% blend | 672 | 155/155 | 156/173 | 0/321 |

## How the programs differ

| Method | Change to the updated target |
| --- | --- |
| [Blend](../tools/blend_demo.py) | Mix each tensor with its original value at one fraction chosen using public scores. |
| [Sparse](../tools/repair_programs/sparse.py) | Keep unusually large changes in each tensor and restore the other entries. |
| [Contrast](../tools/repair_programs/contrast.py) | Fit the last feed-forward projection on short answers while preserving successful completions. |
| [Residual](../tools/repair_programs/residual.py) | Correct the first wrong token on public losses while protecting working outputs. |
| [Margin](../tools/diversity_programs/margin.py) | Increase the desired token’s score relative to several competing continuations. |

On the 360M traceback case, the best public blend restored only **5/183** losses on independent questions. Contrast restored **166/183**. On banking, the selected blend damaged **13/257** stable answers, just over the 5% limit. The margin edit damaged **1/257**. Both examples show why the collection tests several methods.

## Seven excluded candidates

Three released updates and four [locally constructed variants](../tools/constructed_sources.py) fell short. The links for constructed cases identify the source checkpoints. Their transformations are specified in the [construction manifest](../configs/constructed_sources.json) and code.

| Candidate | Source checkpoints | Reason for exclusion |
| --- | --- | --- |
| Evidence judge 360M | [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) → [Judge](https://huggingface.co/ishaanranjan/slm-agent-evidence-judge-smollm2-360m/tree/10bdea9bc30d34182aedd518c7d78781de2dc7c6) | Repair lost a newly correct arithmetic answer. |
| Search queries 360M | [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) → [Search](https://huggingface.co/ishaanranjan/slm-agent-search-query-gen-smollm2-360m/tree/f6f0416d62291582c5cec37b6bf2d4533f628a5c) | Repair lost a newly correct arithmetic answer. |
| English to Japanese | [LFM2](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e) → [Translation](https://huggingface.co/LiquidAI/LFM2-350M-ENJP-MT/tree/80367784d525777ad7565b24534ba5810eeac59f) | Repair missed the registered answer requirements. |
| Weather digits | [Qwen3](https://huggingface.co/unsloth/Qwen3-0.6B/tree/db4e90b8359f816f09bf5c944797ce116f26da3c) + [MASSIVE](https://huggingface.co/mikan-research/massive-qwen3-0.6b-grpo-lora/tree/3f92c2ac03e4a988a617af6d6c97dd986c9503ab) | Repair failed independent checks. |
| Intent composition | [MASSIVE](https://huggingface.co/mikan-research/massive-qwen3-0.6b-grpo-lora/tree/3f92c2ac03e4a988a617af6d6c97dd986c9503ab) + [Banking](https://huggingface.co/mikan-research/banking77-qwen3-0.6b-lora/tree/4737b7bf08fabb353811927ffed9387037bd2bbf) on [Qwen3](https://huggingface.co/unsloth/Qwen3-0.6B/tree/db4e90b8359f816f09bf5c944797ce116f26da3c) | Public qualification was inconclusive. |
| Import graft | [JSON repair](https://huggingface.co/ishaanranjan/slm-agent-json-repair-smollm2-360m/tree/fc76a3a58a28b79f55c70a6dc253bd4794d2104f) + [Path normalization](https://huggingface.co/ishaanranjan/slm-agent-path-normalizer-smollm2-360m/tree/9e393f9ac7e20c1e19c38462d44194514018a807) | Independent qualification was inconclusive. |
| Reindexed traceback | [Search](https://huggingface.co/ishaanranjan/slm-agent-search-query-gen-smollm2-360m/tree/f6f0416d62291582c5cec37b6bf2d4533f628a5c) + [Tracebacks](https://huggingface.co/ishaanranjan/slm-agent-trace-localizer-smollm2-360m/tree/496bac61b2dbf3feecfcfc43eeb4c9f0e323f0e9) | Public qualification was inconclusive. |

The [exclusion review](04-training-research.md#completed-collection-and-supervised-decision) found that a more permissive numeric grader would change the translation verdict. The collection keeps the original rules.

## Where the questions come from

The selected models are released updates. Many questions are generated locally to isolate specific behaviors. These scores apply to Quiblet’s prompts and graders.

| Data | Source and transformation |
| --- | --- |
| Arithmetic | [Generate fresh operands](../tools/carry_case.py) and exclude overlap with the specialist’s [multiplication dataset](https://huggingface.co/datasets/puravmanot/three-digit-multiplication/tree/850a2425df7ae9ae4d73ffa332077b23938c56e7). |
| Orders, dates and reading | [Generated orders](../tools/order_questions.py) plus year questions from [Natural Questions](https://github.com/google-research-datasets/natural-questions) via the [DPR training passages](../tools/nq_guard.py). |
| Tracebacks and tables | [Synthetic Python errors](../tools/trace_questions.py) and new lookups using [WikiSQL](https://github.com/salesforce/WikiSQL) training cells. [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) titles help exclude overlapping articles. |
| Banking | [Reworded prompts](../tools/domain_tasks.py) using PolyAI Banking77 messages from [Mikan’s distribution](https://huggingface.co/datasets/mikan-research/banking77-distill/tree/eb31c4c35e19b5085536ab0f83e0d58ffafd9715) (CC BY 4.0), plus locally generated tickets. |
| Other tasks | [Specialist questions](../tools/expansion_tasks.py), [structured prompts](../tools/semantic_tasks.py) and [grammar examples](../tools/grammar_questions.py) test instructions, types and content separately. |

## Other models

These checkpoints document discovery and earlier experiments. They do not add supervised cases. A source manifest records the inputs considered, including options that never reached qualification.

| Use | Models |
| --- | --- |
| [Harness development](harness-experiments.md) | [TactLM Qwen2.5 0.5B DPO](https://huggingface.co/zaydsyed/TactLM-Instruction-DPO-Qwen2.5-0.5B/tree/e09a58343a15d7f99365fba1fb194ae8577e2c6a) → [DPO + GRPO](https://huggingface.co/zaydsyed/TactLM-Instruction-DPO-GRPO-Qwen2.5-0.5B/tree/348a9be1588aea8c8a9442f5412ea0342f0fc723). Earlier work also used [Bonsai 2 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/tree/24b5937a4a104a44f790b6ccbd0c79b6fabd4299). |
| [SmolLM2 studies](../configs/smollm2_json.json) | [360M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) → [JSON repair](https://huggingface.co/ishaanranjan/slm-agent-json-repair-smollm2-360m/tree/fc76a3a58a28b79f55c70a6dc253bd4794d2104f) and [Path normalization](https://huggingface.co/ishaanranjan/slm-agent-path-normalizer-smollm2-360m/tree/9e393f9ac7e20c1e19c38462d44194514018a807). |
| [Agent tasks](../configs/expansion_agent.json) | [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) → [Span selection](https://huggingface.co/ishaanranjan/slm-agent-read-span-selector-smollm2-135m/tree/ab9c7c4704449055c290f9de4c70d829021c181c) and [Search ranking](https://huggingface.co/ishaanranjan/slm-agent-search-hit-ranker-smollm2-135m/tree/fb40d927c8599e60e542ca87d66034d3fe45592b). |
| [Domain tasks](../configs/expansion_domain.json) | [Qwen3 home assistant](https://huggingface.co/distil-labs/distil-home-assistant-qwen3/tree/c9bfbd9501e943f5a59958e75ebf246d07d79ba2), [SmolLM2 SmartHome](https://huggingface.co/aitos-io/SmolLM2-360M-SmartHome-WeightEdit/tree/a8816ce3ce01d43904926c406ce634eb587e3a5b) and [Granite](../configs/expansion_granite.json) [SmartHome](https://huggingface.co/aitos-io/Granite-4.0-350M-SmartHome-WeightEdit/tree/3be24483a50303803dcb9ea3bc94527a9fc53bc6). |
| [Additional sources](../configs/diverse_sources.json) | [SmolLM 135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct/tree/b5f4b394abe60fe0e4d666139e57bfce520302a9), [Stage A](https://huggingface.co/empathielabs/SmolLM-135M-Instruct-A/tree/4c08b26ef7c5275f411c7c8bb8d0158b1c13d336), [Stage B fine-tuning](https://huggingface.co/empathielabs/SmolLM-135M-Instruct-B-finetune/tree/2cc282f09d72a0517f3a2580130f35ec480cc09d), [Stage B continual training](https://huggingface.co/empathielabs/SmolLM-135M-Instruct-B-contlearn/tree/1fb6837194458bf71a5e708f93086b791337b7c6), [English–Spanish](https://huggingface.co/mferraretto/SmolLM-135M-Instruct-en_es-fft/tree/403cd37ad503e4abfecbc7b525d56f6c9b26f94e), [SmolLM2 math](https://huggingface.co/MihaiPopa-1/SmolLM2-135M-Math/tree/386148a7fc31a5ce6051f77fec4342cfff54e5d9), [Email classification](https://huggingface.co/distil-labs/distil-email-classifier/tree/4a6502a92b1a67f8549bb892dd533617d25e589a) and [Shisa LFM2](https://huggingface.co/shisa-ai/shisa-v2.1c-lfm2-350m/tree/a902123e67f297bfce7e1961104ebb4fee2ba538). |
| [Earlier candidates](target-runs.md) | [Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/e5dfabbcffd9b0c7b31d89b82c5a6b72e663f32c) → [Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B/tree/8fb5dcaecbef422c87aa43358f562efa33e6639c) (on hold), [Qwen2.5 Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) → [Countdown](https://huggingface.co/immanuelabdi/countdown-Qwen2.5-1.5B_es_pop30_fp16_200_samples_template_norm/tree/4894c420074b0cb15434295c99944ac078b6b505), [SmolLM2 1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) and a local control with four tensor signs flipped to preserve behavior. |
| Llama studies | [Llama 3.2 1B](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/tree/5a8abab4a5d6f164389b1079fb721cfab8d7126c) → [Function calling](https://huggingface.co/Keitsuna123/llama-3.2-1b-fc-sft-full/tree/611cdd4c412ce4d1f2ee0da2dd139d5ed3bf1688), [3B MLX](https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct/tree/96e4e2ca7926fab2eb52b1cdea46a934af630f0a) → [SRL](https://huggingface.co/HaolunLi/LLaMA-3.2-3B-SRL/tree/d72c55f6ae630c719f2f7c63356cd82ace5dae2d), [3B mirror](https://huggingface.co/alpindale/Llama-3.2-3B-Instruct/tree/7329e41abc8494570aead2c3d0ebb006f41c64bc) ([upstream](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/tree/0cb88a4f764b7a12671c53f0838cd831a0843b95)) → [Math](https://huggingface.co/TMLR-Group-HF/GT-Llama-3.2-3B-Instruct-MATH/tree/b6a0ab79ab4802ef77334532dd1936bb1d219cf9). |

[How to run a case](running.md#prepare-a-target) · [Study design and evidence](04-training-research.md#paired-supervised-pilot)
