# UNICOUNT V2.2 — GPU152 source snapshot
Status: source review / migration snapshot (not a standalone installer or a verified deployment on a new machine).

This snapshot preserves the active GPU152 web and inference bridge sources, the C2 P0 and C3 FQIE V3 release sources, and the P1/P2/P3/P23/P6 experimental scripts. The paired web revision adds baseline + one selected method and an explicit experimental P23 option for UNICOUNT. Stable is the default; compare-all remains available. P6 is not integrated. See README_SELECTED_DEMO.md. The paired revision passed CPU contract tests only; it is not verified on a GPU or a different host.

## Required before launching on another machine
- Recreate the actual deployed configurations `configs/c2.gpu152.json` and `configs/c3.gpu152.json` from the authorized GPU152 workspace; the `sources/configs/` files are older input configs, not replacements.
- Provide the pinned original UNICOUNT E2E research tree (including E7/UNICOUNT_V2_RUNTIME, locked source manifests, original native WORK/native_probe and frozen policy), WS165 scripts, pinned CountGD++ source/native extension, ZOC/CycleGRPO sources and matching model/checkpoint assets.
- Recreate the native private workspace and its WORK lock using the verified preflight/port procedure. Do not treat the copied deployment_manifest.json as proof of preflight on a new machine.
- Recreate legacy/loc and legacy/thuy/src links or configure equivalent verified source locations; original absolute links are excluded from this snapshot.
- Configure Python 3.12 service environment, separate C3 detector and verifier environments, CUDA libraries, shared assets and offline caches. C3's supplemental Python packages are listed in requirements-c3-verifier-extra.txt; rebuild with the compatible verifier Python, e.g. pip install --target sources/source/c3_verifier_deps -r requirements-c3-verifier-extra.txt using approved wheels. This list is not a complete lock for the entire service.
- Replace server-specific hostname, user/UID and absolute path bindings through a reviewed port; preserve the GPU resource gate and external authorization. Do not remove the checks merely to make a smoke run pass.
- Verify source and model hashes and run real GPU acceptance for all methods before claiming portability. The current web source binds to local port 17862 on the original server and expects its existing GPU environment.

## Publication
Review internal server paths, third-party source licensing and credentials before making the snapshot public. Do not commit weights, environments, request images, private logs or job directories. Backup scripts, absolute symlinks and the copied third-party dependency installation have been omitted; keep the original source-review ZIP privately as the reference. SOURCE_SHA256SUMS contains the current source hashes (the original snapshot remains in Git history), not a full asset lock. No new GPU run was performed during this packaging.
