"""Read raw pilot and restart segments during simulation checks."""

import json

import mdtraj as md
import numpy as np

from cg09_slab_phase_behavior.slab_simulation import FRAME


def segments(directory):
    result = sorted(directory.glob("*.json"))
    starts = [json.loads(p.read_text())["start"] for p in result]
    return [
        (p, s, starts[i + 1] if i + 1 < len(starts) else 2**63 - 1)
        for i, (p, s) in enumerate(zip(result, starts))
    ]


def frames(directory, first, last, stride=FRAME):
    for p, start, end in segments(directory):
        base = (start // FRAME + 1) * FRAME
        limit = min(end, last)
        offset = max(0, (first - base + FRAME - 1) // FRAME)
        step = base + offset * FRAME
        if step > limit:
            continue
        xtc = p.with_suffix(".xtc")
        with md.formats.XTCTrajectoryFile(str(xtc)) as reader:
            reader.seek(offset)
            while step <= limit:
                xyz, _, _, cell = reader.read(min(128, (limit - step) // FRAME + 1))
                if len(xyz) == 0:
                    raise ValueError(
                        f"missing committed frames in {xtc} at step {step}"
                    )
                for x, b in zip(xyz, cell):
                    if step % stride == 0:
                        yield step, x, np.diag(b)
                    step += FRAME
