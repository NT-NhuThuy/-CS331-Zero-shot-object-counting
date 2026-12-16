import ast
import io
import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
E7 = ROOT / "runtime_fixed/E7"


def digest(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def prepare(request, out):

    req = json.loads(Path(request).read_text())

    assert req["schema"] == "unicount_native_action_v1"
    assert req["uses_gt"] is False

    image = Path(req["image_path"]).resolve()

    assert image.is_relative_to(
        ROOT / "runtime_bridge/generalized_sessions"
    )

    assert digest(image) == req["image_sha256"]

    with Image.open(image) as im:

        size = im.size

        if im.format == "JPEG":
            target = image
        else:
            assert im.format == "PNG"

            target = out / "native_transport.jpg"

            with target.open("xb") as f:
                im.convert("RGB").save(
                    f, format="JPEG",
                    quality=95, subsampling=0
                )

    with Image.open(target) as im:
        assert im.format == "JPEG"
        assert im.size == size
        im.verify()

    assert digest(image) == req["image_sha256"]

    meta = {
        "source": str(image),
        "source_sha256": digest(image),
        "transport": str(target),
        "transport_sha256": digest(target),
        "image_size": list(size),
        "quality_if_converted": 95,
        "subsampling_if_converted": 0,
        "gt_used": False
    }

    with (out / "jpeg_transport.json").open("x") as f:
        json.dump(meta, f, indent=2)

    print("NATIVE JPEG TRANSPORT PASS", flush=True)

    return target


def adapted_code(worker):

    tree = ast.parse(worker.read_text())

    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and ast.unparse(n) ==
        "parser.clean_jpeg_data_url(str(image))"
    ]

    assert len(calls) == 1, "Unexpected native JPEG call"

    calls[0].args[0] = ast.Name(
        id="_gpu152_jpeg_path",
        ctx=ast.Load()
    )

    ast.fix_missing_locations(tree)

    return compile(tree, str(worker), "exec")


def install():

    original = subprocess.Popen

    class NativeTransportPopen(original):

        def __init__(self, args, *a, **kw):

            if isinstance(args, (list, tuple)):

                args = list(args)

                for i, value in enumerate(args):

                    if not isinstance(value, (str, Path)):
                        continue

                    p = Path(value)

                    if not p.name.startswith(
                        "native_action_worker"
                    ):
                        continue

                    if (
                        p.resolve().parent == E7.resolve()
                        and p.suffix == ".py"
                        and args[i+1:i+2] == ["infer"]
                        and len(args) == i + 3
                    ):
                        request = Path(args[i+2]).resolve()

                        assert request.is_relative_to(
                            E7 / "native_action_runs"
                        )

                        args[i:] = [
                            str(Path(__file__).resolve()),
                            str(p),
                            str(request)
                        ]

                        print(
                            "GPU152 NATIVE TRANSPORT BOUND",
                            flush=True
                        )

                        break

            super().__init__(args, *a, **kw)

    subprocess.Popen = NativeTransportPopen


if __name__ == "__main__":

    # E1_ALLOCATOR_CAP
    if os.environ.get("E8_GPU_WEIGHT_MIB") == "6144":
        import torch
        free, total = torch.cuda.mem_get_info()
        assert free >= 12 * 2**30, "BLOCKED_NATIVE_VRAM"
        torch.cuda.set_per_process_memory_fraction(min(1.0, 10 * 2**30 / total), device=0)
        print("E1 CUDA ALLOCATOR CAP: 10 GiB", flush=True)

    worker = Path(sys.argv[1]).resolve()
    request = Path(sys.argv[2]).resolve()

    assert worker.parent == E7.resolve()
    assert request.is_relative_to(
        E7 / "native_action_runs"
    )

    code = adapted_code(worker)

    jpeg = prepare(request, request.parent)

    sys.argv = [str(worker), "infer", str(request)]
    sys.path[0] = str(worker.parent)

    exec(code, {
        "__name__": "__main__",
        "__file__": str(worker),
        "__package__": None,
        "_gpu152_jpeg_path": str(jpeg)
    })
