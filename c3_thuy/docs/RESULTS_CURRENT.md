# Historical research results (8 December 2026)

These figures are from the original server experiments, not fresh measurements of this demo package. All cohorts were exposed during development. B0 is the group-local frozen CountGD++ app pseudo3, not a full reproduction of the official paper. No SOTA claim.

## Primary method: FQIE V1

| Cohort | Native MAE | Unary-only MAE | Admission without identity MAE | Full FQIE MAE | Native / full RMSE | Native / full IE |
|---|---:|---:|---:|---:|---:|---:|
| DEV64 (development) | 2.1250 | 0.7500 | 0.9688 | 0.6875 | 7.9883 / 1.6394 | 160 / 76 |
| MUCCA510 (510 present queries) | 22.3922 | 8.3333 | 8.9412 | 8.5176 | 62.5955 / 25.6114 | 13820 / 6340 |
| LVIS128 (64 present + 64 absent) | 1.0078 | 0.7422 | 0.8047 | 0.6484 | 2.1084 / 1.2216 | 141 / 117 |

IE = FP + FN, one-to-one point-in-box matching for MUCCA and IoU50 box matching for DEV/LVIS. Identity ON vs OFF on the same admitted candidates: MAE delta −0.28125 (CI95% [−0.453125, −0.109375]) DEV, −0.423529 ([−0.509960, −0.340292]) MUCCA, −0.15625 ([−0.257813, −0.0625]) LVIS. FQIE does not consistently outperform unary-only; improvements of the whole pipeline cannot be attributed to C3 identity alone.

## JIER extension: matched reacquisition

| Cohort | Pairwise MAE | JIER MAE | Pairwise / joint calls | Pairwise / joint acquisition seconds |
|---|---:|---:|---:|---:|
| MUCCA R06 | 8.5490 | 8.4961 | 1968 / 1842 | 2420.18 / 2244.86 |
| LVIS R09 | 0.6953 | 0.6484 | 99 / 78 | 105.11 / 75.01 |

Same admitted pool, solver and owned edges; cached original pairwise elsewhere. MUCCA paired MAE delta −0.052941 (CI95% [−0.099813, −0.005893]); LVIS −0.046875 ([−0.101563, 0]). Calls reduction 6.40% / 21.21%; not whole-pipeline speedup. Geometry control at matched deletion cardinality does not establish semantic superiority.

## FSC1301 is a different protocol

1190 present + 111 absent. Native MAE 20.3382; native-only AETV 15.3159; AETV+JIER R08 15.7256; exploratory strict consensus replay 15.3659. JIER over-merges in dense scenes. Full recovery FQIE was not evaluated on all FSC1301. AETV/R08 are **not** implemented as separate modes in this demo.

## Costs and limits

Original MUCCA FQIE: 3060 detector forwards, 23829 region encodes, 48275 VLM generations, stage-time sum 23.76 h. LVIS: 768, 367, 998, 26.86 min respectively. These are not directly measured end-to-end latency or peak VRAM. No fresh GPU parity, held-out generalization, or independent physical identity labels established. LVIS absent FPR increases from 0 to 1/64. Results require the exact original artifacts for independent recomputation.

Report SHA-256 (server records):
- MUCCA FQIE: `b5a8d974e1dff05fe816abae2c0119bc3edfa8faaafdf096a391507c3d63c6f7`
- LVIS FQIE: `a01c9a503899566193c85d695169dfbb51a85b6cdf9add85d49d3d4ebaa675f8`
- MUCCA R06: `2dc178b551b99fd673f557aaaef395db1941bf95c0637cfab86e4f78cdcdae81`
- LVIS R09: `ed9a07619fc1e4ba65eaf32ed2abcac8a37d11ba53f59ac68197c67bbcbca817`
- FSC AETV: `b151633c2f459978dd0f3c126fe36acd08cd45ea3a54e60f67a9e00ce17fd32d`
- FSC R08: `9fca3b78ea5eecdefa8249d7082381724f9a893e5cf66bd127f2b9879df73646`

Raw benchmark predictions, images and receipts are intentionally not in the Git source package. Original research backups remain the authoritative benchmark sources. The deployment candidate's single-image joint acquisition differs operationally from the matched reacquisition experiment (fresh evidence, no historical receipts).
