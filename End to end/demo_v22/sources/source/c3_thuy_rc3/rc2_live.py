from live import TwoView, PersistentFQIE
from common import load, require, digest, by_id, publish
from method import infer
from pathlib import Path
from time import monotonic


class RC2(TwoView):

    def _request(self, image, query, warmup=False):

        start = monotonic()

        g = PersistentFQIE._request(
            self, image, query, warmup
        )

        work = Path(g["work_dir"])

        v = load(work / "views.json")

        require(
            v["forwards"] == 6,
            "Unexpected detector forwards"
        )

        require(
            v["pool"] == digest(by_id(g["pool"])),
            "Capture mismatch"
        )

        require(
            len(v["completed"]) == 4
            and len(set(v["completed"])) == 4,
            "Incomplete tile capture"
        )

        arms = (
            g["raw_evidence"]
            .get("controller", {})
            .get("arms", {})
        )

        require(
            "F1_unary" in arms or not g["pool"],
            "Missing F1"
        )

        native = arms.get("F1_unary", [])

        rescue = [
            x for x in g["instances"]
            if x["role"] == "rescue"
        ]

        require(
            set(by_id(native)) == {
                x["id"] for x in g["instances"]
                if x["role"] == "baseline"
            },
            "Native mismatch"
        )

        t = monotonic()

        z = infer(
            native,
            rescue,
            v["full"],
            v["tiles"]
        )

        z.update(
            schema="fqie-rc2-live-v1",
            solve_seconds=monotonic()-t,
            query=g["query"],
            image_sha256=g["image_sha256"],
            work_dir=str(work),
            detector_forwards=v["forwards"]
        )

        publish(work / "rc2_result.json", z)

        return dict(
            **z,
            global_before=g,
            encode_profile=g["encode_profile"],
            verify_profile=g["verify_profile"],
            request_wall_seconds=monotonic()-start
        )
