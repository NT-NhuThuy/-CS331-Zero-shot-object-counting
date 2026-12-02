# S1 Semantic Proposal Verifier — Frozen Protocol V1

## Goal

Learn proposal-level semantic correctness before structural counting.

Final intended formulation:

    y_hat = sum_i s_i * r_i

where:

- s_i: semantic probability that raw proposal i is target-bearing
- r_i: structural instance contribution

S1 must support both:

1. RECOVER target-bearing raw proposals rejected by native CountGD++ filtering.
2. REJECT raw proposals that do not correspond to the queried target.

## Proposal source

Use frozen CountGD++ in TEXT-ONLY mode.

Input:
- image
- positive query text
- no positive visual exemplar boxes
- no negative text
- no negative visual prompts

Capture decoder outputs BEFORE app.py native filtering.

Do not modify CountGD++ forward().

## Semantic supervision

### Verified-absent LVIS pair

Because target category is listed in LVIS neg_category_ids:

- every raw proposal is semantic NEGATIVE.

### Present pair — exhaustive category

A raw proposal is semantic POSITIVE if either:

- max IoU with annotated target GT >= 0.30
- OR the proposal contains the center of at least one annotated target GT box.

A raw proposal is semantic NEGATIVE only if:

- max IoU with annotated target GT <= 0.10
- AND the proposal contains no annotated target GT center.

Otherwise:

- IGNORE.

### Present pair — category in not_exhaustive_category_ids

Annotated target instances remain valid positives.

Therefore:

- use the same POSITIVE rule above;
- all proposals not positively matched are IGNORE;
- never assign NEGATIVE based only on missing overlap.

## Why center containment is allowed

Semantic target-bearing proposals may correspond to:
- one target instance,
- duplicate proposals,
- merged proposals containing multiple target instances.

A strict one-to-one IoU>=0.5 rule would incorrectly discard valid merged target-bearing proposals.

## Split policy

Training:
- LVIS Semantic TRAIN V1 only.

Development:
- frozen LVIS Semantic DEV V1 only.

Semantic TEST:
- SEALED.
- must not be used for architecture, threshold, feature or checkpoint selection.

FSC147 original VAL:
- sealed during S1 development.

FSC147 official TEST:
- sealed.

## Initial S1 feature families

CountGD internal:
- positive official score
- positive content-only score
- rest score
- semantic margins
- proposal box geometry
- decoder hidden state when available

Vision-language:
- global CLIP image-query score
- proposal crop-query CLIP similarity in later ablation

Structural labels or GT-derived quantities must never be inference inputs.

## Native threshold

CountGD++ native confidence threshold 0.23 is a baseline decision,
NOT a hard pre-filter for S1 training or inference.

S1 must be able to inspect proposals below 0.23.

## Evaluation

Proposal level:
- AUROC
- Average Precision
- target-bearing recall
- negative rejection

Pair level:
- PRESENT target availability / recovery
- ABSENT selected-proposal count
- zero-proposal accuracy

Joint counting is evaluated only after semantic verification is combined
with the structural resolver.
