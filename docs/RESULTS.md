# Results

## Which failures cross zero?

Of 650 penalized failures, 32 across 16 prompts had positive advantages. Of those, 27 came from groups with only one correct answer, which could serve as a reference for failures but had no other correct reference for itself. The within-prompt AUROC thus excludes those groups. A positive weight alone does not determine how the joint update changes an answer's probability.

A group needs one correct answer and at least two failures for this penalty to distinguish failures. The training history meets that criterion in 1,361/2,000 groups of 16. The original learned-model evaluation and later sample meet it in 5/500 and 132/500 groups of eight respectively. These are opportunities, not measured training-time advantages.

The median distance from the learned gradient to 32 reassignments was 24.83% of its norm. Across all 496 pairs of reassignments the median was 23.88% using the same denominator. The pairs share draws. The corresponding exact root mean square distances are 24.60% and 24.11%. [Calculations and sign-change records](../experiments/credit/audit.json).

## Learning on a four-bit task

| Policy | Binary | Ordered | Shuffled | Reversed | Ordered − shuffled (pp) | Ordered − binary (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Four bit logits | 54.57% | 67.54% | 44.78% | 6.69% | +22.76 [22.30, 23.22] | +12.97 [12.67, 13.26] |
| Sixteen word logits | 88.37% | 79.06% | 80.05% | 79.92% | −0.99 [−1.08, −0.89] | −9.31 [−9.79, −8.83] |

The last two columns give paired differences in percentage points with unadjusted 95% Student intervals. The shuffle comparison was primary. The comparison with binary rewards is a secondary analysis of the same seeds.

These are mean exact success probabilities after 50 on-policy updates, over 256 paired seeds. Each policy started uniform (6.25%). [Protocol](../experiments/credit/PROTOCOL.md) and [per-seed results](../experiments/credit/learning.json). This controlled task does not test the learned distance or reasoning generalization.

After inspecting the primary results, I repeated the comparison on seeds 256–511. Each row changes one setting. These runs share seeds across rows. At eight words per group the total sample count is halved.

| Group size | Step size | Ordered minus shuffled, bits (pp) | Ordered minus shuffled, words (pp) |
|---|---:|---:|---:|
| 8 | 0.25 | +20.89 | −0.53 |
| 16 | 0.125 | +18.63 | −0.51 |
| 16 | 0.5 | +6.34 | −0.02 |

## Saved language-model sample

The offline comparison uses 500 MATH-500 prompts with eight completions each. The model-gradient replay covers all 185 mixed groups in that sample. Historical training used groups of 16; these counts describe the later test sample.

| Measurement | Result | Population |
|---|---:|---|
| Learned–binary advantage cosine | 0.9786 | 500 prompts, 8 completions each |
| Learned–length advantage cosine | 0.9684 | Same saved sample |
| Learned–length within-group residual cosine | 0.2303 | Same saved sample |
| Prompts permitting within-incorrect differentiation | 132 / 500 | 185 mixed groups, including 53 with one incorrect completion |
| Learned–binary model-gradient cosine | 0.9844 | All 185 mixed groups, 1,480 completions |
| Learned residual norm / binary-gradient norm | 17.48% | Same complete replay |
| Learned–length residual-gradient cosine | −0.0026 | Same complete replay |
| Learned squared residual norm / exact permutation expectation | 1.0824× | Conditional on fixed computed gradients |
| Length squared residual norm / its own exact expectation | 2.3213× | Conditional on the same computed gradients |

The learned ratio lies within the range of its 32 sampled reassignments
(0.8994–1.1500); four draws exceed the observed norm. No length-penalty shuffles
were collected. Its 2.3213× ratio is descriptive, with no significance or
learning-quality claim. Length also enters sequence-mean gradient weighting;
the replay does not isolate that interaction.

## Gradient scale and assignment

![Residual-gradient scale and exact permutation references](../figures/preview.png)

The left panel compares the residual gradient with the learned assignment. Gray points are the 32 within-incorrect permutations of the learned penalties. The horizontal dashed line marks the root expected squared residual norm for those permutations, divided by the binary-gradient norm. The right panel compares each rule with its own exact expectation. It includes the learned and length assignments, plus the sampled learned permutations.

These permutations preserve advantage geometry while changing which completion receives each penalty. The resulting gradient differences establish assignment sensitivity; they do not identify which assignment improves learning.

## Inspect the records

| Question | Record |
|---|---|
| What are the offline advantage comparisons? | [Full geometry](../experiments/offline/results/tables/full_geometry.csv) |
| How do learned and length residuals compare? | [Assignment summary](../experiments/assignment/results/summary.json) |
| What did the complete model replay measure? | [Replay summary](../experiments/replay/results/summary.json) |
| Where are all 32 sampled assignments? | [Permutation ledger](../experiments/replay/results/permutation_draws.csv) |
| How is the exact expectation calculated? | [Per-group reference](../experiments/replay/results/group_reference.csv) |
| Where does each paper claim come from? | [Evidence map](EVIDENCE_MAP.md) |

For estimator details and limitations, see [Model replay](MODEL_REPLAY.md) and [Scope](SCOPE.md). For the earlier 32-group subset, use the explicitly labelled pilot records; its measurements are not the full-sample results.
