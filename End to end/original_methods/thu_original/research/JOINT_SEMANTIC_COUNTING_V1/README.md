# JOINT SEMANTIC COUNTING V1

## Goal

A robust counter must solve BOTH:

1. WHAT:
   Is the queried object actually present / is this proposal the queried object?

2. HOW MANY:
   If it is the queried object, how many physical instances does the proposal represent?

## Final formulation

For proposal i:

- s_i = semantic correctness / target probability
- r_i = structural contribution from instance resolver

Final count:

    y_hat = sum_i s_i * r_i

## Desired behavior

PRESENT query:
    semantic score high for correct proposals
    structural resolver fixes duplicate / merged proposals
    final count approaches GT

ABSENT query:
    semantic score approaches zero
    final count approaches zero even if CountGD proposes distractors

## Components

A. CountGD++ proposal generator

B. Semantic Proposal Verifier
   Inputs may include:
   - proposal crop
   - query text
   - CountGD decoder HS
   - CountGD confidence
   Output:
   - s_i in [0,1]

C. Structural Instance Resolver
   Existing V4 / V5 family:
   - REDUCE
   - KEEP
   - EXPAND
   Output:
   - r_i >= 0

D. Global Presence Auxiliary
   Auxiliary supervision only initially.
   Do NOT use as a hard zero gate by default.

## Development protocol

Structural:
    FSC147 INNER_TRAIN 71 classes
    FSC147 DEV_UNSEEN 18 classes

Semantic:
    LVIS TRAIN verified positive + verified negative pairs
    LVIS VAL held out

Current FSC147 original VAL / official TEST:
    not used for method tuning

Existing verified absent111:
    diagnostic/evaluation only
    not training

## Core metrics

Present:
    MAE
    RMSE

Absent:
    Mean False Count
    Zero Accuracy

Semantic:
    Presence Recall
    Absent Rejection / False Positive behavior

Joint:
    Unified MAE
    Joint counting success

## Status

V4:
    official FSC147 TEST improvement over CountGD exists

V5:
    structural research ongoing

Presence:
    verified absent evaluation exists
    not solved

Next:
    build verified semantic supervision from LVIS
    then train proposal-level semantic verifier
