import os
import sys
import json
import stat
import struct
import hashlib
import inspect
import runpy
import shutil

from pathlib import Path, PurePosixPath

JOBROOT = Path(os.environ["JOBROOT"]).resolve()
ROOT = Path(os.environ["ROOT"])
ORIGINAL_E7 = ROOT / "outputs/E7_NATIVE_INTEGRATION"
RT = ORIGINAL_E7 / "UNICOUNT_V2_RUNTIME"
ORIGINAL_WORK = ROOT / "outputs/E3B_THUY_NATIVE_V14"

PRIVATE = Path(os.environ["DEMO_DEPLOY"]) / "runtime_fixed"
PRIVATE_E7 = PRIVATE / "E7"
PRIVATE_WORK = PRIVATE / "WORK"

EXPECTED_TREE = (
    "77b481068ae742b093c9a2b55a02c1d7679aaa67"
)

EXPECTED_COMMIT = (
    "2ecbc4331d6730d017f52a4a97bbcbae7d5d714a"
)

EXPECTED_LOCK = (
    "58bf9637ec4ae733d52c42bf7fe6c36567"
    "ea0b1651e82379c47acec02e5ceab7"
)

OLD_PREFIX = (
    "/mlcv1/WorkingSpace/Personal/core_baotg/"
)

NEW_PREFIX = "/mlcv1/WorkingSpace/Personal/core_baotg/"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# GPU152 HASH PROGRESS
_original_sha = sha

def sha(path):
    import time
    p = Path(path)
    size = p.stat().st_size
    large = size >= 100 * 1024**2
    started = time.monotonic()

    if large:
        print(
            f"HASHING: {p.name} | {size / 1024**3:.2f} GiB",
            flush=True
        )

    result = _original_sha(path)

    if large:
        print(
            f"HASH COMPLETE: {p.name} | "
            f"{time.monotonic() - started:.2f}s",
            flush=True
        )

    return result



def load(path):
    return json.loads(Path(path).read_text())


def write(path, text):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def object_hash(kind, data):

    header = (
        kind + " " + str(len(data))
    ).encode() + b"\0"

    return hashlib.sha1(header + data).digest()


def tree_hash(node):

    entries = sorted(
        node.items(),
        key=lambda item:
            item[0] + (
                b"/" if isinstance(item[1], dict)
                else b""
            )
    )

    raw = b""

    for name, item in entries:

        if isinstance(item, dict):
            mode = b"40000"
            digest = tree_hash(item)
        else:
            mode, digest = item

        raw += mode + b" " + name + b"\0" + digest

    return object_hash("tree", raw)


def verify_offline_tree(repo):

    repo = Path(repo).resolve()

    raw = (repo / ".git/index").read_bytes()

    require(raw[:4] == b"DIRC", "Invalid index")

    version, count = struct.unpack(
        ">II", raw[4:12]
    )

    require(
        version in (2, 3),
        "Unsupported index version: " + str(version)
    )

    require(
        hashlib.sha1(raw[:-20]).digest() == raw[-20:],
        "Index checksum mismatch"
    )

    offset = 12
    tree = {}
    seen = set()

    for _ in range(count):

        start = offset

        mode = struct.unpack(
            ">I", raw[offset+24:offset+28]
        )[0]

        digest = raw[offset+40:offset+60]

        flags = struct.unpack(
            ">H", raw[offset+60:offset+62]
        )[0]

        require(
            not flags & 0x3000,
            "Unmerged source entry"
        )

        offset += 62

        if flags & 0x4000:
            require(version == 3, "Invalid flags")
            offset += 2

        end = raw.index(b"\0", offset)
        name = raw[offset:end]

        offset = start + (
            (end + 1 - start + 7) // 8
        ) * 8

        rel = PurePosixPath(os.fsdecode(name))

        require(
            not rel.is_absolute()
            and ".." not in rel.parts
            and ".git" not in rel.parts,
            "Invalid tracked path"
        )

        require(
            name not in seen,
            "Duplicate tracked path"
        )

        seen.add(name)

        p = repo / str(rel)

        if mode == 0o120000:

            data = os.fsencode(os.readlink(p))

            actual = object_hash("blob", data)

        else:

            require(
                mode in (0o100644, 0o100755),
                "Unsupported tracked file mode"
            )

            require(
                stat.S_ISREG(p.lstat().st_mode),
                "Tracked file is not regular: " + str(p)
            )

            h = hashlib.sha1()

            h.update(
                b"blob " +
                str(p.stat().st_size).encode() +
                b"\0"
            )

            with p.open("rb") as f:
                for chunk in iter(
                    lambda: f.read(1024 * 1024), b""
                ):
                    h.update(chunk)

            actual = h.digest()

        require(
            actual == digest,
            "Tracked source changed: " + str(p)
        )

        node = tree
        parts = name.split(b"/")

        for part in parts[:-1]:
            node = node.setdefault(part, {})

        node[parts[-1]] = (
            format(mode, "o").encode(),
            digest
        )

    actual_tree = tree_hash(tree).hex()

    require(
        actual_tree == EXPECTED_TREE,
        "Pinned source tree mismatch: " + actual_tree
    )

    print(
        "OFFLINE SOURCE TREE PASS:",
        actual_tree,
        "| tracked files:", count,
        flush=True
    )


def install_detector():

    from countlab.integrations import countgd_official as m

    expected = (
        "61ce4614399719a369a608ea3b0b826d3"
        "a15e32bf3acc1935a4abda8f1628d7c"
    )

    require(
        sha(m.__file__) == expected,
        "Original detector adapter hash mismatch"
    )

    require(
        m.SOURCE_COMMIT == EXPECTED_COMMIT,
        "Unexpected source commit"
    )

    source = inspect.getsource(m.inspect_assets)

    old = (
        '                if _git(repo, "rev-parse", "HEAD") '
        '!= p["source_commit"]:\n'
        '                    blockers.append('
        '"upstream source commit mismatch")\n'
        '                if _git(repo, "status", '
        '"--porcelain", "--untracked-files=no"):\n'
        '                    blockers.append('
        '"upstream has tracked modifications; '
        'no silent CUDA/source patch")\n'
    )

    require(
        source.count(old) == 1,
        "Detector validation source differs"
    )

    source = source.replace(
        old,
        "                verify_offline_tree(repo)\n",
        1
    )

    source = source.replace(
        "upstream commit and selected source files inspected",
        "pinned tree and tracked source verified offline"
    )

    m.verify_offline_tree = verify_offline_tree

    exec(
        compile(
            source,
            "ws165_offline_asset_validation",
            "exec"
        ),
        m.__dict__
    )

    print(
        "OFFLINE DETECTOR ADAPTER INSTALLED",
        flush=True
    )



# WS165_ACTUAL_LOADER_PATH_V2

_install_detector_previous = install_detector


def install_detector():

    import textwrap

    _install_detector_previous()

    from countlab.integrations import countgd_official as m

    from zoc.backends.countgd_grounding.backend import (
        CountGDBackend
    )

    actual_backend = Path(
        inspect.getfile(CountGDBackend)
    ).resolve()

    expected_backend = (
        Path(os.environ["ZOC_SRC"]) /
        "zoc/backends/countgd_grounding/backend.py"
    ).resolve()

    require(
        actual_backend == expected_backend,
        "Unexpected ZOC backend imported"
    )

    require(
        actual_backend.is_file()
        and os.access(actual_backend, os.R_OK),
        "Actual ZOC backend is not readable"
    )

    original_init = m._TorchOfficialEngine.__init__

    code = textwrap.dedent(
        inspect.getsource(original_init)
    )

    old = (
        'file_sha(original / '
        '"zoc/backends/countgd_grounding/backend.py")'
    )

    new = "file_sha(_ws165_actual_backend)"

    require(
        code.count(old) == 1,
        "Unexpected loader provenance implementation"
    )

    code = code.replace(old, new, 1)

    m._ws165_actual_backend = actual_backend

    namespace = {}

    exec(
        compile(
            code,
            "ws165_loader_provenance_v2",
            "exec"
        ),
        m.__dict__,
        namespace
    )

    m._TorchOfficialEngine.__init__ = (
        namespace["__init__"]
    )

    print(
        "ACTUAL ZOC BACKEND:",
        actual_backend,
        flush=True
    )

    print(
        "ACTUAL ZOC SHA256:",
        sha(actual_backend),
        flush=True
    )

    print(
        "LOADER PROVENANCE PATH FIX PASS",
        flush=True
    )



# WS165_V7_OFFLINE_NATIVE_SOURCE_V3

_install_detector_v2 = install_detector


def install_detector():

    _install_detector_v2()

    import ast
    import inspect
    import hashlib
    import textwrap

    from loc_v7_provider import OriginalV7Provider

    original = OriginalV7Provider.bind_detector

    if getattr(original, "_ws165_offline_v3", False):
        return

    expected = (
        "3bee2ab0a48c564991fd87b75f0be681df"
        "69e7efa8acc3c4f1863cc2ce9f1b9a"
    )

    repo = Path(os.environ["CGD"]).resolve()

    def verified_source_read(args):

        require(
            list(args) == [
                "git",
                "-C",
                str(repo),
                "show",
                "HEAD:test_dataset.py"
            ],
            "Unexpected V7 native source request"
        )

        p = repo / "test_dataset.py"

        raw = p.read_bytes()

        actual = hashlib.sha256(raw).hexdigest()

        require(
            actual == expected,
            "V7 native source SHA256 mismatch"
        )

        print(
            "V7 OFFLINE NATIVE SOURCE PASS:",
            actual,
            flush=True
        )

        return raw

    tree = ast.parse(
        textwrap.dedent(
            inspect.getsource(original)
        )
    )

    matches = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        fn = node.func

        if not (
            isinstance(fn, ast.Attribute)
            and fn.attr == "check_output"
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "subprocess"
        ):
            continue

        literals = [
            n.value
            for n in ast.walk(node)
            if isinstance(n, ast.Constant)
        ]

        if (
            "git" in literals
            and "HEAD:test_dataset.py" in literals
        ):
            matches.append(node)

    require(
        len(matches) == 1,
        "Unexpected V7 bind_detector source"
    )

    call = matches[0]

    require(
        len(call.args) == 1
        and not call.keywords,
        "Unexpected native source call signature"
    )

    call.func = ast.Name(
        id="_ws165_verified_native_source",
        ctx=ast.Load()
    )

    ast.fix_missing_locations(tree)

    namespace = {}

    original.__globals__[
        "_ws165_verified_native_source"
    ] = verified_source_read

    exec(
        compile(
            tree,
            "ws165_v7_offline_binding_v3",
            "exec"
        ),
        original.__globals__,
        namespace
    )

    replacement = namespace["bind_detector"]

    replacement._ws165_offline_v3 = True

    OriginalV7Provider.bind_detector = replacement

    print(
        "V7 OFFLINE BINDING INSTALLED",
        flush=True
    )


def verify_source_manifest():

    manifest = load(
        RT / "e8_source_manifest.json"
    )

    require(
        not manifest["missing"],
        "Incomplete source manifest"
    )

    for entry in manifest["files"]:

        p = ROOT / entry["path"]

        require(
            sha(p) == entry["sha256"],
            "Source mismatch: " + str(p)
        )

    print(
        "ORIGINAL SOURCE MANIFEST PASS",
        flush=True
    )


def prepare_native():

    PRIVATE_E7.mkdir(
        parents=True, exist_ok=True
    )

    PRIVATE_WORK.mkdir(
        parents=True, exist_ok=True
    )

    lock_path = (
        ORIGINAL_WORK /
        "native_probe/runtime_lock.json"
    )

    require(
        sha(lock_path) == EXPECTED_LOCK,
        "Original native runtime lock changed"
    )

    lock = load(lock_path)

    mapped = {}

    for key in (
        "model_dir",
        "vq_sam2_path",
        "sam2_path"
    ):

        old = lock[key]

        require(
            old.startswith(OLD_PREFIX),
            "Unexpected native path: " + old
        )

        mapped[key] = old.replace(
            OLD_PREFIX,
            NEW_PREFIX,
            1
        )

        p = Path(mapped[key])

        require(
            p.exists() and os.access(p, os.R_OK),
            "Native asset unavailable: " + str(p)
        )

        print(
            "NATIVE PATH PASS:",
            key, p,
            flush=True
        )

    model = Path(mapped["model_dir"])

    for name, expected in lock[
        "model_files_sha256"
    ].items():

        require(
            sha(model / name) == expected,
            "Native model hash mismatch: " + name
        )

    print("NATIVE MODEL HASH PASS", flush=True)

    for name in (
        "native_probe",
        "identity_unary_original.py",
        "common.py",
        "recovered_runtime_report.json"
    ):

        src = ORIGINAL_WORK / name
        dst = PRIVATE_WORK / name

        require(
            src.exists(),
            "Native source missing: " + str(src)
        )

        if dst.is_symlink():

            require(
                dst.resolve() == src.resolve(),
                "Native private link mismatch"
            )

        else:

            require(
                not dst.exists(),
                "Unexpected private file: " + str(dst)
            )

            dst.symlink_to(
                src,
                target_is_directory=src.is_dir()
            )

    worker_src = (
        ORIGINAL_E7 / "native_action_worker.py"
    )

    worker = worker_src.read_text()

    anchor = "lock = load(lock_path)"

    require(
        worker.count(anchor) == 1,
        "Unexpected native worker source"
    )

    worker = worker.replace(
        anchor,
        anchor + "\n" +
        "lock.update(" + repr(mapped) + ")\n",
        1
    )

    compile(worker, "native_ws165_worker", "exec")

    write(
        PRIVATE_E7 / "native_action_worker.py",
        worker
    )

    recovery = (
        ORIGINAL_E7 / "live_recovery_worker.py"
    ).read_text()

    anchor = "import torch\n"

    require(
        recovery.count(anchor) == 1,
        "Unexpected recovery worker source"
    )

    recovery = recovery.replace(
        anchor,
        anchor +
        "from ws165_runtime_fix import install_detector\n"
        "install_detector()\n",
        1
    )

    compile(recovery, "recovery_ws165_worker", "exec")

    write(
        PRIVATE_E7 / "live_recovery_worker.py",
        recovery
    )

    shutil.copyfile(
        ORIGINAL_E7 / "smoke_loc_v7_feedback.py",
        PRIVATE_E7 / "smoke_loc_v7_feedback.py"
    )

    report = {
        "profile": "WS165_OFFLINE_RUNTIME_V1",
        "original_lock_sha256": EXPECTED_LOCK,
        "original_native_worker_sha256": sha(worker_src),
        "derived_native_worker_sha256": sha(
            PRIVATE_E7 / "native_action_worker.py"
        ),
        "derived_recovery_worker_sha256": sha(
            PRIVATE_E7 / "live_recovery_worker.py"
        ),
        "native_paths": mapped,
        "original_source_modified": False,
        "gt_used": False
    }

    write(
        PRIVATE / "deployment_manifest.json",
        json.dumps(report, indent=2)
    )

    print(
        "PRIVATE NATIVE WORKSPACE READY",
        flush=True
    )


def preflight():

    verify_source_manifest()

    verify_offline_tree(
        Path(os.environ["CGD"])
    )

    prepare_native()

    print(
        "WS165 OFFLINE DEPLOYMENT PREFLIGHT PASS",
        flush=True
    )


def main():

    if sys.argv[1:] == ["preflight"]:
        preflight()
        return

    # Native query subprocess.
    if (
        len(sys.argv) == 3
        and sys.argv[2] == "native"
    ):

        session = sys.argv[1]

        require(
            (PRIVATE / "deployment_manifest.json").is_file(),
            "Private native runtime not prepared"
        )

        os.environ["E7"] = str(PRIVATE_E7)
        os.environ["WORK"] = str(PRIVATE_WORK)

        import torch

        total = torch.cuda.mem_get_info()[1]

        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 14 * 2**30 / total),
            device=0
        )

        install_detector()

        import live_low_vram_native_v4_fixed as v4

        # WS165_GPU_BOOST_V1
        if os.environ.get("UC_NATIVE_BOOST") == "1":

            from ws165_boost_tools import capped_prepare

            v4.prepare_worker = capped_prepare(
                v4.prepare_worker
            )

            print(
                "NATIVE GPU BOOST 8192 ENABLED",
                flush=True
            )


        for module in (v4, v4.v3, v4.old):

            if hasattr(module, "E7"):
                module.E7 = PRIVATE_E7

            if hasattr(module, "WORK"):
                module.WORK = PRIVATE_WORK

        script = RT / "live_unicount_generalized.py"

        sys.argv = [
            str(script),
            session,
            "native"
        ]

        runpy.run_path(
            str(script),
            run_name="__main__"
        )

        return

    stage = sys.argv[1]

    require(
        stage in {
            "feedback", "gate",
            "thu", "native", "evaluate"
        },
        "Unexpected stage"
    )

    if stage == "feedback":
        install_detector()

    runner = (
        JOBROOT / "scripts/full_resume_ws165.py"
    )

    sys.argv = [str(runner), stage]

    runpy.run_path(
        str(runner),
        run_name="__main__"
    )


if __name__ == "__main__":

    # GPU152_JPEG_TRANSPORT_V1
    import sys
    if sys.argv[-1] == "native":
        from native_jpeg_transport import install
        install()
    main()
