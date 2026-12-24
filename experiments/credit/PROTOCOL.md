# Four binary checks

This CPU experiment tests whether a matched assignment control can distinguish learning curves when success is known exactly. It is a mechanism example with an intentionally informative score, separate from the retrospective Qwen study. This local plan fixes the following choices before running the simulation. It is not a public preregistration.

* A single action is a four-bit word. Only 1111 succeeds. Train four independent Bernoulli logits or a categorical softmax over the same 16 actions, initially uniform. Compare arms within each parameterization.
* Draw one group of 16 on-policy actions per step, for 50 steps. Use one ascent step of size 0.25 on the mean of the detached advantages times the action log likelihood. Use population SD plus 0.0001. No replay, clipping, KL, momentum or parameter sharing across runs.
* Use binary correctness alone, or subtract one unit per failed check in mixed groups only. Compare the original penalty assignment, a fresh uniform permutation among failures, and the reverse ranking of that exact penalty multiset, breaking ties uniformly. All homogeneous groups have zero advantages.
* Use 256 independent seed indices (0 through 255) paired across arms within each policy. Couple the uniforms used for action sampling. Draw separate random ranks for assignment and ties. A shared seed does not keep samples identical after policies diverge.
* Primary comparison for each policy is ordered minus shuffled in exact success probability after step 50. Report paired means and approximate 95% Student intervals across seeds. Retain binary and reverse controls, step 0, 1, 10, 25 and 50 values, and per-seed endpoints. No selection by trial result. These intervals measure simulation variability only.
* Separately enumerate all 16 words once as a fixed group at initialization. Compare the derivative of success along the update for ordered, mean shuffled and reversed credit. Check with central differences. This group is a diagnostic, not a sampled training batch.

A word has fixed length and cannot abstain. This task has no held-out input distribution. It does not test language generation, learned distances or generalization.

## Exploratory sensitivity analysis

After inspecting the primary results, repeat all four arms on new seed indices 256–511. Change one setting at a time, using eight words at learning rate 0.25 or sixteen words at 0.125 and 0.5. Use the first eight of each step's sixteen draws for the smaller groups. Keep the number of updates fixed. These runs reuse seeds across settings and the smaller groups use fewer words. Compare assignments within settings only. All secondary intervals are descriptive and unadjusted.
