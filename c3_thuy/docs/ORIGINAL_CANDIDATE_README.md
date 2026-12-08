# JIER V1 — Joint Instance Evidence Reasoning

**Engineering candidate, not validated release.** This is a separate single-image CLI derived from FQIE_GITHUB_RELEASE_V1. R06 results are pending. Original FQIE source is unchanged. The only intended algorithm change is identity acquisition: joint triplet reasoning on edge-owned admitted candidates, legacy pairwise fallback elsewhere. No training, new threshold, or GT input.

## Pipeline

Image + category → frozen CountGD++ pseudo3 / tile recovery → SAMTok rectangle encoding → inherited unary admission → edge-covered joint partition reasoning → inherited explicit-SAME complete-link reconciliation → instances and count.

- [JIER method and R04 pilot](docs/JIER_METHOD.md)
- [Validation and remaining gates](docs/VALIDATION.md)
- [FQIE baseline method](docs/METHOD.md), [baseline results](docs/RESULTS.md), [baseline source provenance](docs/SOURCE_PROVENANCE.json)
- [Candidate tests](docs/JIER_TESTS.md), [third-party obligations](docs/THIRD_PARTY.md)

## Installation / assets (Linux, one NVIDIA GPU)

The original run used separate detector (Python 3.10, CUDA 12.1 Torch) and verifier (Python 3.12, CUDA 12.8 Torch) environments. Reuse those environments for first parity testing. The two requirements files are dependency/version guides, not validated complete clean-install locks. Install the external model repos' own requirements and the listed runtime dependencies into the corresponding environments. Do not mix both stacks in one Python process. The detector's recorded package versions are checked exactly; Python path/build string is not compared because relocation is intended. The verifier's full package lock is absent; use the original environment for parity.

Provide the exact restored CountGD++ source checkout, matching checkpoint and BERT directory; the exact runtime CycleGRPO source tree (including SAM2 YAML files), matching CycleGRPO-4B and SAMTok auxiliary checkpoints. Obtain these under their applicable licenses; no arbitrary replacement checkout or downloads are performed. `configs/assets.lock.json` contains known hashes and model revisions. Missing upstream source and configuration files cannot be recovered from the uploaded ZIP. Do not bypass checks to force a different model to run. Full upstream closure and BERT bytes have not been independently verified.

```bash
cp configs/local.example.json configs/local.json
# Edit the 8 local paths in configs/local.json.
# Expose a single authorized GPU, for example:
export CUDA_VISIBLE_DEVICES=0
python scripts/infer.py --config configs/local.json --preflight
```

Preflight checks the known dependency hashes and detector package versions; it does not run a model. For inference:

```bash
python scripts/infer.py --config configs/local.json \
  --image /path/to/image.jpg --query 'apples' --output outputs/result.json
```

Add `--keep-workdir outputs/run1` (a new directory) to retain intermediate evidence. By default temporary evidence is deleted after execution. No dataset, annotations, or GT are required. Each neural stage is a separate subprocess. Output contains `count`, `instances`, `trace`, unary/identity verdicts and long-context audit events; candidate IDs and xyxy boxes are in the source image coordinate frame. Existing output is not overwritten. GPU memory exhaustion fails rather than silently changing images or model precision. No fixed VRAM floor is introduced.

## CPU tests

```bash
python -m unittest discover -s tests -v
```

No model or network is required for these tests. They check evidence policy, complete-link invariants and a mocked pipeline, not neural accuracy. The original FQIE benchmark numbers are not JIER results. Before public release, run fresh inference with exact assets and compare intermediate evidence and final outputs against the locked R06 JIER branch. Then test clean installation. See `docs/VALIDATION.md`. Confirm license/permissions before public release; no license has been assumed or granted here.
