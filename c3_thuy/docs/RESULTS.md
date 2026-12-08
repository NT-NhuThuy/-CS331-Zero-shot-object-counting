# FQIE V1 results (original implementation, 2026-12-07)

| Cohort | Queries | F3 MAE | F3 RMSE | F3 instance error | F3 point F1 |
|---|---:|---:|---:|---:|---:|
| DEV64 (exposed) | 64 | 0.6875 | 1.6394 | 76 @IoU50; 98 @IoU75 | — |
| MUCCA v1.0 (200 images; positive-only) | 510 | 8.5176 | 25.6114 | 6340 (point matching) | 74.7430% |

Original MUCCA matched application-native MAE 22.3922; F3 reduction 61.96%. On fixed admitted set, identity reconciliation reduced MAE by 0.423529 (image-cluster 95% CI [-0.509960,-0.340292]) and total point instance error by 374. Unary-only had lower MAE (8.3333) and IE (6186) than full F3; thus F3 superiority over unary-only is not supported. No SOTA or semantic-over-geometry superiority claim. Custom point metrics are not official PrACo++ metrics, and do not establish physical identity accuracy. No absence assessment on MUCCA. Long-context handling amended during original run; original models and image inputs preserved.

These are reported results for the original locked experiment, not new measurements of this GitHub refactor. Original method SHA and report SHA in SOURCE_PROVENANCE.json. CPU tests establish only the tested source-level/software parity. Fresh neural parity and clean-environment install remain unverified.
