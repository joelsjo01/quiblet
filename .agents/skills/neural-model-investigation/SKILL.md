---
name: neural-model-investigation
description: Implement or debug Quiblet model inspection, activation or parameter interventions, and experiment execution with correct reset and replay. Use for building these tools, not for general literature discussion.
---

# Neural-model investigation

Build a working path from a target and investigation strategy to measured behavior,
replayable interventions and independently checked outcomes. Follow the repository
AGENTS.md and the selected task contract; the backend and target family remain open.

## Execution and intervention mechanics

- Inspect the actual target modules, tokenizer, templates, dtypes and backend before
  choosing an integration. Use ordinary PyTorch hooks or one suitable established
  intervention library; add another framework only for a concrete missing capability.
- Compare instrumented execution against ordinary execution with no intervention.
  A no-op intervention should preserve outputs within the declared numerical tolerance.
  Keep input tokens, padding, positions, decoding settings and precision comparable.
- Record an intervention as executable data: checkpoint revision, module/component,
  token or decoding positions, source activation or parameter values, transformation,
  and ordering. Check tensor shape, device and dtype at the boundary. Save the actual
  changed values or reproducible operation, not only a natural-language explanation.
- Capture only the activations needed by the experiment. Preserve gradients for
  gradient-based methods; use inference-only execution when gradients are unnecessary.
- Own the entire intervention lifecycle. For raw hooks, retain handles and remove
  them in try/finally. Restore changed parameters, buffers and adapter state even on
  failure. Reset generation caches and relevant RNG state according to the contract.
  Verify restoration through a subsequent clean run and relevant state comparisons.
- Keep target state isolated across strategies. Parallel workers must not mutate one
  shared target instance concurrently. Account for checkpoint copies and caches when
  profiling memory and execution cost.
- Execute generated strategies through a worker boundary whose controller enforces
  the declared time, action and resource limits. A strategy cannot redefine its own
  checker or increase its budget. On forced termination, discard the worker's target
  state and reconstruct it before reuse; do not assume its cleanup code ran.

Check the consequential behavior: ordinary/no-op equivalence, intended intervention
effect, exception cleanup, clean replay and absence of cross-case state leakage.
Integrate these checks into the working execution path. Record material findings
in the current stage document; create no separate routine report.

## Upstream references

Read the reference for the chosen backend and installed version when implementing:

- [PyTorch module hooks and state](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
- [PyTorch functional parameter execution](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html)
- [pyvene intervention documentation](https://stanfordnlp.github.io/pyvene/)
- [TransformerLens documentation](https://transformerlensorg.github.io/TransformerLens/)

Do not interpret a successful activation intervention as proof of a uniquely faulty
weight or a useful permanent repair; evaluate the submitted outcome separately.
