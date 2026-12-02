# UNICOUNT V2 — Source Release

Integrated zero-shot object counting research implementation.

## Components

- CountGD++ pinned official detector adapter
- C1: A3, V4, Joint, CLIP, active T08/T11
- C2: V7 feedback, V7.5 multiview, Qwen NF4
- C3: FQIE, SAMTok, CycleGRPO, Safe IIC
- Frozen decision policy and staged live inference
- Slurm deployment and resumable evaluation

## Main entrypoints

- outputs/E7_NATIVE_INTEGRATION/UNICOUNT_V2_RUNTIME/live_unicount_generalized.py
- outputs/E7_NATIVE_INTEGRATION/UNICOUNT_V2_FROZEN/decision_policy.py
- deployment/ws165/scripts/full_resume_ws165.py
- deployment/ws165/scripts/full_live.slurm

## External assets

Not bundled: datasets, model weights, BERT, CLIP weights,
Qwen checkpoints, SAMTok auxiliary checkpoints, native CUDA
extensions, virtual environments and inference receipts.

CountGD++ upstream commit:
2ecbc4331d6730d017f52a4a97bbcbae7d5d714a

CycleGRPO source commit:
a0a45c561310201a6078f58f60928f03a71a2e67

CycleGRPO-4B revision:
7fe0d9505bcd7b26733d9b792e85219aedca4c7c

Qwen3-VL-4B-Instruct revision:
ebb281ec70b05090aa6165b016eac8ec08e71b17

The companion runtime-input ZIP preserves selected original
method bytes. Keep it outside version control. To restore
the expected archive location locally, use its contents as
outputs/TEAM_ORIGINAL_METHODS_20261125_003351.zip.

GitHub-facing notebooks have execution outputs removed.
Their hashes differ from the original runtime notebooks.

The Slurm scripts preserve server-specific paths and require
configuration changes on another machine.

## Evaluation limitations

FSC1301 is an exposed reference benchmark, not an independent
sealed test set. Frozen evidence evaluation is separate from
fresh live execution. Do not claim full live completion unless
the corresponding 1301-query evaluation has completed.

## Release checks

Review RELEASE_MANIFEST.json for missing dependencies and
excluded files. Review credentials, licenses and third-party
redistribution rights before publishing this repository.

This archive is a source snapshot, not a self-contained
Windows executable distribution.
