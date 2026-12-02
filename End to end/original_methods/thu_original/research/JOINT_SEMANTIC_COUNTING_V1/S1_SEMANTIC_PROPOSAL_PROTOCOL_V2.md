# S1 Semantic Proposal Verifier — Frozen Protocol V2

## Motivation

Protocol V1 treated any proposal containing at least one annotated
target center as semantic-positive.

A TRAIN smoke audit showed that this rule over-labeled generic large
proposals:

- 82.5% of V1 positives were center-only positives.
- Median normalized area of center-only positives was about 0.86.
- Many near-full-image proposals had very low target IoU but contained
  several target centers.

Therefore center containment alone is not sufficient evidence that a
proposal corresponds to the queried target.

V2 replaces unrestricted center containment with a constrained
multi-instance cluster rule.

## Goal

Learn proposal-level semantic target correspondence before structural
counting.

Final intended formulation:

    y_hat = sum_i s_i * r_i

where:

- s_i = semantic target probability
- r_i = structural instance contribution

## Proposal source

Use frozen CountGD++ in TEXT-ONLY mode.

Capture all 900 decoder proposals before native confidence filtering.

No confidence threshold is applied before semantic labeling or S1
inference.

## Verified-absent LVIS pair

If the queried category is listed in LVIS neg_category_ids:

    ALL 900 raw proposals = NEGATIVE.

## Present pair

For every proposal compute:

1. max_instance_iou:
   maximum IoU with any annotated target GT box.

2. center_count:
   number of annotated target GT centers inside the proposal.

3. merged_cluster_iou:
   if center_count >= 2:
      - collect target GT boxes whose centers lie inside the proposal;
      - form the tight enclosing box of those target GT boxes;
      - compute IoU between the proposal and that tight target-cluster box.
   otherwise:
      merged_cluster_iou = 0.

### POSITIVE

A proposal is POSITIVE if either:

A. Single/ordinary target evidence:

    max_instance_iou >= 0.30

OR

B. Multi-instance merged target evidence:

    center_count >= 2
    AND
    merged_cluster_iou >= 0.30

This preserves useful merged proposals without labeling arbitrary
full-image boxes positive merely because they contain target centers.

### NEGATIVE — exhaustive present category only

A proposal is NEGATIVE only if:

    max_instance_iou <= 0.10
    AND
    center_count == 0

### IGNORE

All remaining proposals are IGNORE.

## Present non-exhaustive category

Annotated target GT remains valid positive evidence.

Apply the same POSITIVE rules.

All non-positive proposals are IGNORE.

Do not assign negatives from unmatched regions because LVIS annotation
may be incomplete for that category.

## Inference

GT-derived IoU, center_count and merged_cluster_iou are supervision
quantities only.

They must never be inference features.

## Split policy

TRAIN:
    frozen LVIS Semantic TRAIN V1.

DEV:
    frozen LVIS Semantic DEV V1.

Semantic TEST:
    SEALED.

FSC147 original VAL:
    sealed during S1 development.

FSC147 official TEST:
    sealed.

## Fixed thresholds

Single-instance positive IoU:
    0.30

Merged target-cluster IoU:
    0.30

Clean negative max IoU:
    0.10
