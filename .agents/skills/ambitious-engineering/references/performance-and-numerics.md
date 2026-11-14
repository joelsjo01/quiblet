# Performance and numerical systems

Use when performance, numerical accuracy or hardware execution is part of the
task. Preserve the agreed behavioral and resource contract while optimizing.

## Optimize the complete workload

- Treat the complete user workflow as the product. Profile representative execution
  and attribute time, allocations, transfers, dispatches, synchronization and idle
  gaps. Optimize a subsystem when its cost matters to the whole path.
- Estimate the plausible end-to-end gain before adding complexity. If the upper
  bound is within noise or too small to justify the cost, choose a more meaningful
  bottleneck. Count setup, compilation, loading and amortization where relevant.
- Prefer removing passes, transfers, waits, allocations and unnecessary work.
  Preserve persistent state for its actual lifetime. Look through cheap-looking
  abstractions for hidden copies, conversions and synchronization.
- Use microbenchmarks to explain a cost or compare a mechanism. Accept a claimed
  performance improvement only when the representative production path improves
  beyond measurement noise without violating correctness or resource constraints.
- Measure release builds on comparable inputs and hardware. Separate cold and warm
  behavior where relevant, repeat runs, report variation and interleave alternatives
  when drift could bias results. Account for thermals and system contention when
  practical. Include memory use and tail behavior when they affect the product.

## Keep hardware and numerical contracts explicit

- Treat dimensions, strides, packing, alignment, aliasing, precision, device
  residency, cache positions and synchronization as correctness properties where
  applicable. State buffer ownership, lifetime and committed state at boundaries.
- Keep layout and backend specialization behind narrow interfaces. Specialize for
  measured shapes or formats; preserve meaningful architectural differences rather
  than forcing them through an abstraction that hides their costs or semantics.
- Fallbacks must expose changes in backend, precision, residency or performance
  when those changes matter to the contract. Test unavailable-device behavior if
  supported. Compiler dependency tracking must cover relevant private headers as
  well as public interfaces.

## Verify independently

- Use a small independent implementation, trusted golden output or parity check.
  Exercise relevant boundary shapes, tails, precision limits and state reuse/reset.
  Do not use the optimized algorithm as its own correctness oracle.
- Derive tolerances from expected numerical error and accumulation behavior.
  Investigate discrepancies; never loosen thresholds solely to pass a candidate.
- Keep diagnostics observational where possible. A separate benchmark path can
  accidentally bypass the expensive behavior or bug present in production.
- Trace a measured gain to its cause. Preserve reproduction inputs and results;
  remove rejected candidates and temporary instrumentation from shipped code.

Before committing to a design, be able to explain the whole-path problem, plausible
gain, changing invariants, simpler alternatives, independent verification and how
to remove the complexity if the idea fails. Resolve only the uncertainty that
matters; these questions do not require a separate report or approval stage.
