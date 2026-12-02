# S1 Proposal Training Sampler V1

## Raw candidate pool

CountGD++ produces exactly 900 raw decoder proposals per image-query pair.

No confidence threshold or semantic-margin threshold is applied before
semantic labeling.

S1 inference must be able to score all 900 raw proposals.

## Positive proposals

Keep ALL proposals labeled POSITIVE by
S1_SEMANTIC_PROPOSAL_PROTOCOL_V1.

Positive proposals are never downsampled in V1.

## Negative proposals

After clean semantic labels are assigned, retain at most 48 NEGATIVE
proposals per pair:

1. 16 negatives with highest pos_official_score.
2. 16 negatives with highest semantic_margin_official.
3. 16 deterministic random negatives from remaining clean negatives.

Deduplicate proposal indices across the three groups.

If fewer than 48 clean negatives exist, keep all available negatives.

## Verified-absent pairs

All 900 raw proposals are clean semantic negatives before sampling.

Apply the same 48-negative sampler.

## Present exhaustive pairs

Use POSITIVE / NEGATIVE / IGNORE labels from the frozen semantic
proposal protocol.

Keep all positives and sampled clean negatives.

## Present non-exhaustive pairs

Keep all labeled positives.

All non-positive raw proposals remain IGNORE.

Do not synthesize negatives from unmatched proposals.

## Determinism

Random negative sampling must be deterministic per pair using a fixed
global seed and a stable pair identifier.

## Storage

Decoder hidden states may be stored as float16.

Scalar scores and geometry may be stored as float32.

GT-derived quantities are supervision metadata only and must not be
inference features.
