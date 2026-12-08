# CS331 — C3: FQIE V1 & JIER

Independent work of Thúy. FQIE V1 is the primary method, JIER is a research extension. This directory is intentionally isolated from the existing UNICOUNT, C1 and C2 source. It does not replace the old integration contract or claim the new C3 has been integrated into UNICOUNT.

**Release status: deployment candidate.** The algorithm modules come from the previously packaged FQIE/JIER source. The Gradio UI, single-image mode selection and evidence export/replay are new. CPU tests and a local Gradio smoke test are documented below; full fresh GPU parity and clean neural installation remain unverified. R06/R08/R09 historical experiment runners and raw archives are not bundled.

## Quick start — Windows, CPU illustration

From PowerShell at the repository root (after copying the `c3_thuy` directory):

```powershell
Set-Location .\c3_thuy
py -3.12 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv-demo\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv-demo\Scripts\python.exe -B app.py
```

Open **http://127.0.0.1:7860**. Python 3.12 is recommended; use another supported Python 3.10+ if needed. No activation, CUDA, models or dataset are needed for the CPU examples. The examples are original synthetic diagrams with hand-authored evidence; actual solver code computes the result. They are not neural predictions. The replay tab requires a previously exported live JSON and the exact original image. No fallback pretends to run a model.

## Live mode — Linux / existing GPU server

Use the original CountGD++ detector Python 3.10 + CUDA 12.1 Torch environment and the CycleGRPO verifier Python 3.12 + CUDA 12.8 Torch environment. The demo UI is a third, lightweight Python environment. The listed detector/verifier requirements are version guides, not complete tested installation locks. Reuse the exact original environments first. The original weights and upstream source are **not** distributed. See [third-party notices](docs/THIRD_PARTY.md) and [asset lock](configs/assets.lock.json). In particular the exact restored CountGD++ tree and SAM2 YAML files are needed; an arbitrary upstream checkout does not guarantee parity. Do not disable hash checks to force compatibility. Full historical BERT and source-tree hashes are not known.

```bash
cd c3_thuy
python3 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r requirements-demo.txt
cp configs/local.example.json configs/local.json
# EDIT all eight paths to the existing assets and two Python executables.
export CUDA_VISIBLE_DEVICES=0 # use the GPU allocated to you; for Slurm respect scheduler allocation
.venv-demo/bin/python scripts/infer.py --config configs/local.json --preflight
.venv-demo/bin/python -B app.py --config configs/local.json --port 7860
```

For the original research workspace, `scripts/configure_server.py --root /path/to/thuy` can generate the eight-path config instead of editing it manually. It refuses missing paths or an existing output. If the original verifier dependencies were provided via the `FQIEPP_RUNTIME_DEPS` directory, set `FQIE_VERIFIER_PYTHONPATH` to its absolute path before preflight and launch; only verifier subprocesses will receive that path. Use exact original assets.

Do not overwrite an existing scheduler-provided CUDA_VISIBLE_DEVICES value. Preflight checks known assets/dependencies, not a neural forward. If missing assets, missing CUDA, OOM or any other error occurs, live inference fails with the process log; it does not resize inputs silently or switch models. In the live tab select **FQIE** or **JIER**, upload JPG/PNG, and enter an English object category. Inference uses separate subprocesses for detection, SAMTok, verification and CPU reconciliation, and can take substantial time. GPU availability is not guaranteed by a fixed VRAM threshold.

For use on a remote GPU server, keep the app bound to localhost. From your Windows terminal (with your authorized SSH connection and the actual host/user):

```powershell
ssh -N -L 7860:127.0.0.1:7860 <user>@<gpu-host>
```

Then open http://127.0.0.1:7860 locally. If using Slurm, launch on the allocated compute node and use your cluster's authorized tunnel procedure; do not run GPU workloads on a login node. No public Gradio share link is enabled.

### Live CLI (no Gradio needed)

```bash
python scripts/infer.py --config configs/local.json --method fqie \
  --image /path/to/image.jpg --query 'apple' --output outputs/result.json
# use --method jier for the extension; add --keep-workdir outputs/raw_run for intermediate evidence
```

Output: count, instances (original-image xyxy boxes), pool, unary verdicts, relations, trace, VLM call counts, joint evidence when applicable, input SHA256 and wall times per subprocess stage. Existing outputs are never silently overwritten. `demo_outputs/` contains live UI outputs and logs; it is ignored by Git. The replay interface validates image SHA and complete planned evidence coverage and recomputes the solver. It does not authenticate the evidence source or constitute neural inference. No GT required for either mode.

## Method and contribution

1. CountGD++ frozen pseudo3, two full forwards and four recovery tiles (2x2, 20% overlap). Native pass-two threshold .23, text threshold 0; raw/tile rescue candidates bounded to two. Pair budget four. These are historical resource caps, not trained identity thresholds.
2. SAMTok encodes rectangle regions (not object segmentation masks); frozen CycleGRPO-4B verifies semantics and whole-instance validity. Dual YES admits rescue; dual NO removes native; unresolved native is preserved.
3. Explicit-SAME complete-link reconciliation only merges when every member pair has SAME evidence, not from transitive closure. Native-first representative priority; multiple compatible groups cause abstention from merging. Missing relation is not proof of sameness.
4. JIER packs owned overlap edges into triplets/wedges/pairs, chooses a physical-object partition with six option/order rotations, projects only owned edges, and uses the same solver. Unowned or remaining edges fall back to original pairwise. No training, fine-tuning, new learned classifier or SAM3.

See [method](docs/METHOD.md), [JIER](docs/JIER_METHOD.md), [latest historical results](docs/RESULTS_CURRENT.md), [original source provenance](docs/SOURCE_PROVENANCE.json), [release notes](docs/RELEASE_NOTES.md). Older docs are retained for provenance; current results and this README supersede old status wording. FQIE and JIER live candidate modes are not the historical matched R06/R09 experiments; FSC AETV is not a selectable method in this demo.

## Git scope

Copy only `c3_thuy/` into the existing repo. Stage only that directory. Never commit `configs/local.json`, environments, weights, dataset images, raw experiment receipts or user-uploaded images/logs. Check group and upstream redistribution permissions before pushing publicly; no new license is granted by this packaging. Keep the branch/private repository internal until permissions are confirmed.
