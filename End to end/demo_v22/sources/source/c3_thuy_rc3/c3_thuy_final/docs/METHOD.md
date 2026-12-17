# Frozen Query-only Evidence (FQIE)

Input: one image and category text, no user-supplied exemplar or GT. Output: representative boxes in original pixel xyxy coordinates, count and identity decision trace.

1. Frozen CountGD++ application pseudo3 uses two full-image passes, four 2×2 recovery tiles with overlap 0.2, native score threshold 0.23 and text threshold 0. The second pass supplies native hypotheses; text-passing raw slots and tiles supply rescue hypotheses. Keep all native hypotheses and at most two distinct rescue rectangles via the original ranking policy.
2. Encode all selected native and rescue hypotheses and pair endpoints using SAMTok rectangle masks, not independently segmented instance masks. Frozen CycleGRPO asks the original two unary yes/no/uncertain questions. Dual YES -> TARGET, dual NO -> NON_TARGET, otherwise UNRESOLVED. Keep native except NON_TARGET, admit rescue only TARGET.
3. Original routing selects up to four overlapping pairs involving rescue, ordered by IoU (no native-native pairs). Frozen CycleGRPO compares physical identity with three answer-option rotations. Average normalized log scores; invalid output or exact tie abstains. Geometry is routing, not identity truth.
4. Sort admitted hypotheses native first, descending confidence then ID. Append to a group only when every pair relation to members is explicit SAME and exactly one group is compatible. Otherwise create a singleton. Return one representative per group, using the same ordering. Missing evidence never triggers a merge.

No training/fine-tuning. Budgets and detector operating point are inherited fixed protocol values, not new tunable thresholds. F3 is the only public prediction output. Unary verification is necessary to this full pipeline; the independent identity contribution is reconciliation. Do not attribute the full pipeline improvement to identity alone.
