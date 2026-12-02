import os
import runpy

from pathlib import Path

import countlab.integrations.thu_t11_live_loop as t11

from active_adapter import plan_adapter

previous = t11.plan_next_action

# Replace planner at runtime only.
t11.plan_next_action = plan_adapter

try:

    print("R4A ORIGINAL T08 ACTIVE", flush=True)

    # R37 already attaches original C3 to final output.
    launcher = (
        Path(os.environ["R37"])
        / "launch_c3_live.py"
    )

    runpy.run_path(
        str(launcher),
        run_name="__main__"
    )

finally:

    t11.plan_next_action = previous
