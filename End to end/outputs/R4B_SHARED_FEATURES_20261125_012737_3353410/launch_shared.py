import os
import runpy

from pathlib import Path

from c1_live import install, restore

install()

try:

    print("R4B LIVE C1 ACTIVE", flush=True)

    runpy.run_path(
        str(Path(os.environ["R4A"]) / "launch_active.py"),
        run_name="__main__"
    )

finally:

    restore()
