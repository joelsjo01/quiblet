---
name: investigator-training
description: Build or debug Quiblet investigator training data, tool rollouts, reward integration, SFT/RL code and authorized training runs. Use for concrete training implementation, not to prescribe a model or algorithm during project exploration.
---

# Investigator training

Deliver a functioning training path with saved configurations, reloadable trained
weights and measured investigator behavior. Follow AGENTS.md and the selected
capability. Keep target execution and outcome checking callable independently of
the trainer. Use established training components instead of a new training stack.

## Connect the actual investigation to learning

- Preserve complete trajectories: ordered messages, policy actions, tool observations,
  sampled token identities where needed, termination/truncation reasons, outcome,
  costs, case identity and policy version. Keep hidden checker data out of policy
  messages. Reset target state between rollouts.
- Inspect actual tokenization and loss masks. For SFT on tool conversations, verify
  that the intended assistant actions are supervised and padding, user messages and
  tool observations are excluded as appropriate. Do not assume a chat template emits
  a correct assistant mask. Prevent truncation or packing from silently changing the
  action/observation boundary or removing the verified outcome.
- For online RL, connect sampled actions and their log probabilities to the policy
  version that generated them. Use the selected trainer's supported tool/environment
  or rollout interface; check its installed API rather than inventing an adapter
  from an old example. Preserve required policy-token masks and group identities.
- Convert the independent checker's result into the selected reward contract.
  Distinguish execution failure, timeout, invalid action and an unsuccessful valid
  investigation. Enforce preservation constraints for selective repair. Avoid length,
  fluency and layer-label rewards unless evidence justifies their role.

## Establish learning and carry the build through

Use a bounded update to verify finite gradients, nonzero intended parameter changes,
correct frozen parameters and usable reward variation. Identical rewards within all
GRPO groups are a useful diagnostic when GRPO is the chosen method. Verify a saved
checkpoint reloads and executes investigations; a declining training loss alone is
insufficient evidence of improved investigation.

Profile complete episodes and updates: target runs, policy generation, model
residency, instrumentation, optimizer state, sequence length and replay/checking.
Then complete the authorized training milestone and its frozen/SFT/RL comparison.
The small learning probe is an integration check, not the final achievement.

Keep runs inside existing authorization and budget. This skill neither submits
cloud jobs nor publishes checkpoints automatically. Retain local scripts/configs
so the actual run can be reproduced.

## Current implementation references

If using TRL/PEFT, consult the relevant current docs for the installed version:

- [SFT data, templates and loss masks](https://huggingface.co/docs/trl/sft_trainer)
- [GRPO rewards, tools and custom rollouts](https://huggingface.co/docs/trl/grpo_trainer)
- [Training memory trade-offs](https://huggingface.co/docs/trl/reducing_memory_usage)
- [PEFT and adapter implementations](https://huggingface.co/docs/peft/index)

These are implementation resources, not a decision to use GRPO, LoRA or a specific
model. Retrieve other official documentation when the chosen stack differs.
