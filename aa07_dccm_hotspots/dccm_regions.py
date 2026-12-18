import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

THRESHOLD = 0.35
MIN_PIXELS = 9
MIN_SEPARATION = 4
MERGE_DISTANCE = 3.0


def select_regions(table):
    values = table.to_numpy(float)
    residues = table.index.to_numpy(int)
    ii, jj = np.indices(values.shape)
    eligible = jj - ii >= MIN_SEPARATION
    candidates = []
    for sign in [1, -1]:
        active = eligible & (sign * values >= THRESHOLD)
        groups, n = label(active, structure=np.ones((3, 3), int))
        for group in range(1, n + 1):
            cells = np.argwhere(groups == group)
            if len(cells) < MIN_PIXELS:
                continue
            pairs = [(int(residues[i]), int(residues[j])) for i, j in cells]
            candidates.append(dict(pairs=pairs, sign=sign))

    # Join neighboring patches of the same sign by their actual threshold cells,
    # rather than chaining expanded display boxes across unrelated regions.
    changed = True
    while changed:
        changed = False
        for i, one in enumerate(candidates):
            for j in range(i + 1, len(candidates)):
                two = candidates[j]
                if one["sign"] != two["sign"]:
                    continue
                if (
                    cdist(
                        np.asarray(one["pairs"]),
                        np.asarray(two["pairs"]),
                        metric="chebyshev",
                    ).min()
                    <= MERGE_DISTANCE
                ):
                    pairs = sorted(set(one["pairs"]) | set(two["pairs"]))
                    if min(b for a, b in pairs) - max(a for a, b in pairs) < 2:
                        continue
                    merged = dict(pairs=pairs, sign=one["sign"])
                    candidates = [
                        item for k, item in enumerate(candidates) if k not in [i, j]
                    ] + [merged]
                    changed = True
                    break
            if changed:
                break

    lookup = {int(r): i for i, r in enumerate(residues)}
    candidates.sort(
        key=lambda item: (
            np.mean([a + b for a, b in item["pairs"]]),
            np.mean([b - a for a, b in item["pairs"]]),
        )
    )
    regions = []
    for number, item in enumerate(candidates, 1):
        pairs = item["pairs"]
        changes = np.array([values[lookup[a], lookup[b]] for a, b in pairs])
        peak = int(np.argmax(np.abs(changes)))
        regions.append(
            dict(
                region_id=number,
                threshold=THRESHOLD,
                min_component_pixels=MIN_PIXELS,
                min_sequence_separation=MIN_SEPARATION,
                direction="increase"
                if item["sign"] == 1
                else ("decrease" if item["sign"] == -1 else "mixed"),
                residue_i_start=min(a for a, b in pairs),
                residue_i_end=max(a for a, b in pairs),
                residue_j_start=min(b for a, b in pairs),
                residue_j_end=max(b for a, b in pairs),
                n_core_pairs=len(pairs),
                mean_delta=float(changes.mean()),
                mean_absolute_delta=float(np.abs(changes).mean()),
                peak_pair=list(pairs[peak]),
                peak_delta=float(changes[peak]),
                core_pairs=[list(pair) for pair in pairs],
            )
        )
    return regions


def assign_shared_ids(regions_by_map):
    """Match selected same-sign patches by biological-residue location."""
    reference_stem = "dccm_delta_7-140_minus_WT_common7-140_100-400ns"
    target_stem = "dccm_delta_41-140_minus_WT_common41-140_100-400ns"
    reference = regions_by_map[reference_stem]
    target = regions_by_map[target_stem]
    scores = np.zeros((len(reference), len(target)))
    for i, one in enumerate(reference):
        common = np.array(
            [pair for pair in one["core_pairs"] if min(pair) >= 41], float
        )
        if not len(common):
            continue
        alo, ahi = common.min(axis=0), common.max(axis=0)
        for j, two in enumerate(target):
            if one["direction"] != two["direction"]:
                continue
            other = np.asarray(two["core_pairs"], float)
            blo, bhi = other.min(axis=0), other.max(axis=0)
            overlap = np.maximum(0, np.minimum(ahi, bhi) - np.maximum(alo, blo) + 1)
            intersection = float(np.prod(overlap))
            nearest = float(cdist(common, other, metric="chebyshev").min())
            center_distance = float(np.linalg.norm((alo + ahi - blo - bhi) / 2))
            if intersection <= 0 and not (nearest <= 6 and center_distance <= 12):
                continue
            union = float(
                np.prod(ahi - alo + 1) + np.prod(bhi - blo + 1) - intersection
            )
            scores[i, j] = (
                1
                + intersection / union
                + 0.1 / (1 + nearest)
                + 0.01 / (1 + center_distance)
            )
    matched = {}
    if scores.size:
        rows, columns = linear_sum_assignment(-scores)
        matched = {
            int(j): int(reference[i]["region_id"])
            for i, j in zip(rows, columns)
            if scores[i, j] > 0
        }
    next_id = max((int(r["region_id"]) for r in reference), default=0) + 1
    for region in reference:
        region["local_region_id"] = int(region["region_id"])
    for index, region in enumerate(target):
        region["local_region_id"] = int(region["region_id"])
        if index in matched:
            region["region_id"] = matched[index]
        else:
            region["region_id"] = next_id
            next_id += 1
    target.sort(key=lambda region: region["region_id"])
    mapping = []
    for shared_id in sorted(
        {r["region_id"] for rows in regions_by_map.values() for r in rows}
    ):
        row = dict(shared_region_id=shared_id)
        count = 0
        for key, stem in [("7-140", reference_stem), ("41-140", target_stem)]:
            region = next(
                (r for r in regions_by_map[stem] if r["region_id"] == shared_id), None
            )
            row[f"{key}_selected"] = region is not None
            if region is not None:
                count += 1
                row["direction"] = region["direction"]
                for field in [
                    "local_region_id",
                    "residue_i_start",
                    "residue_i_end",
                    "residue_j_start",
                    "residue_j_end",
                    "n_core_pairs",
                ]:
                    row[f"{key}_{field}"] = region[field]
        row["selected_in_both_maps"] = count == 2
        mapping.append(row)
    return mapping


from aa01_system_setup.constructs import OUT

maps = {}
for k, first in [("7-140", 7), ("41-140", 41)]:
    stem = f"dccm_delta_{k}_minus_WT_common{first}-140_100-400ns"
    maps[stem] = select_regions(
        pd.read_csv(OUT / "data/matrices" / (stem + ".csv"), index_col=0)
    )
pd.DataFrame(assign_shared_ids(maps)).to_csv(
    OUT / "data/matrices/delta_regions.csv", index=False
)
