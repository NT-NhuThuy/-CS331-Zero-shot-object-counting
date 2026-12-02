import os
import runpy

from pathlib import Path

import feature_policy

from recovery_policy import (
    make_views,
    wrap_planner
)

from countlab.integrations.t10_live_recovery import (
    LiveQwenRecoveryExecutor
)

old_init = LiveQwenRecoveryExecutor.__init__

old_plan = feature_policy.plan_next_action


def init_with_multiscale(self, *args, **kwargs):

    old_init(self, *args, **kwargs)

    views = make_views(*self.image_size)

    if views:

        self.tile_lookup = {
            vid: tuple(v["crop"])
            for vid, v in views.items()
        }

    print(
        "R4E AVAILABLE VIEWS:",
        len(self.tile_lookup),
        flush=True
    )


LiveQwenRecoveryExecutor.__init__ = (
    init_with_multiscale
)

feature_policy.plan_next_action = wrap_planner(
    old_plan
)

try:

    print("R4E TARGETED RECOVERY ACTIVE", flush=True)

    runpy.run_path(
        str(
            Path(os.environ["R4D2"])
            / "launch_feature_routing.py"
        ),
        run_name="__main__"
    )

finally:

    LiveQwenRecoveryExecutor.__init__ = old_init

    feature_policy.plan_next_action = old_plan
