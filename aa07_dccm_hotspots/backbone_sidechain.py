import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, label

from aa01_system_setup.constructs import DT, FIRST, LAST, NFRAMES, OUT, SYSTEMS

MIN_SEPARATION = 4
OCCUPANCY_THRESHOLD = 0.15
DELTA_THRESHOLD = 0.12
MIN_CORE_PAIRS = 2
MIN_PATCH_SCORE = 0.6
BOX_PADDING_Q = 2.8
BOX_PADDING_D = 2.4
BOX_CLEARANCE = 1.0


def read_matrix(stem):
    frame = pd.read_csv(OUT / f"data/matrices/{stem}.csv", index_col=0)
    if not np.array_equal(frame.index.to_numpy(int), frame.columns.to_numpy(int)):
        raise ValueError(f"{stem}: matrix axes disagree")
    if not np.allclose(frame, frame.to_numpy().T):
        raise ValueError(f"{stem}: matrix not symmetric")
    return frame


def patch_polygon(pairs, lower, upper):
    # q is along the diagonal; d is perpendicular. Use one triangle to merge overlapping patches.
    pairs = np.array(pairs, float)
    x, y = pairs[:, 1], pairs[:, 0]
    q, d = (x + y) / 2, (x - y) / 2
    q0, q1 = q.min() - BOX_PADDING_Q, q.max() + BOX_PADDING_Q
    d0, d1 = max(0.3, d.min() - BOX_PADDING_D), d.max() + BOX_PADDING_D
    vertices = np.array(
        [[q0 + d0, q0 - d0], [q1 + d0, q1 - d0], [q1 + d1, q1 - d1], [q0 + d1, q0 - d1]]
    )
    # Clip edges against the map, preserving a convex polygon at boundaries.
    polygon = vertices.tolist()
    for axis, boundary, keep_greater in [
        (0, lower - 0.35, True),
        (0, upper + 0.35, False),
        (1, lower - 0.35, True),
        (1, upper + 0.35, False),
    ]:
        clipped = []
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            inside_a = a[axis] >= boundary if keep_greater else a[axis] <= boundary
            inside_b = b[axis] >= boundary if keep_greater else b[axis] <= boundary
            if inside_a:
                clipped.append(a)
            if inside_a != inside_b:
                t = (boundary - a[axis]) / (b[axis] - a[axis])
                crossing = (np.array(a) + t * (np.array(b) - a)).tolist()
                clipped.append(crossing)
        polygon = clipped
    return polygon


def boxes_too_close(a, b, clearance=BOX_CLEARANCE):
    """Conservative separating-axis check for convex, clipped highlight boxes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    for polygon in [a, b]:
        for edge in np.roll(polygon, -1, axis=0) - polygon:
            length = np.linalg.norm(edge)
            if length < 1e-10:
                continue
            axis = np.array([-edge[1], edge[0]]) / length
            pa, pb = a @ axis, b @ axis
            if max(pb.min() - pa.max(), pa.min() - pb.max()) >= clearance:
                return False
    return True


def combine_patches(members, lower, upper):
    """Keep directional subgroups when enlarged spatial regions are merged."""
    pairs = sorted({tuple(pair) for member in members for pair in member["core_pairs"]})
    peak = max(members, key=lambda item: abs(item["anchor_value"]))
    region = peak.copy()
    signs = {item["sign"] for item in members}
    region.update(
        sign=next(iter(signs)) if len(signs) == 1 else 0,
        direction=(
            "occupancy"
            if not peak["delta"]
            else (
                "mixed"
                if len(signs) > 1
                else ("increase" if peak["sign"] > 0 else "decrease")
            )
        ),
        core_pairs=[list(pair) for pair in pairs],
        n_core_pairs=len(pairs),
        score=sum(item["score"] for item in members),
        residue_i_start=min(a for a, b in pairs),
        residue_i_end=max(a for a, b in pairs),
        residue_j_start=min(b for a, b in pairs),
        residue_j_end=max(b for a, b in pairs),
        merged_candidate_ids=[item["candidate_id"] for item in members],
    )
    # Keep a rectangular outline in diagonal coordinates, including merged areas.
    region["polygon"] = patch_polygon(pairs, lower, upper)
    region["directional_groups"] = []
    for sign in sorted(signs, reverse=True):
        subgroup = [item for item in members if item["sign"] == sign]
        anchor = max(subgroup, key=lambda item: abs(item["anchor_value"]))
        group_pairs = sorted(
            {tuple(pair) for item in subgroup for pair in item["core_pairs"]}
        )
        region["directional_groups"].append(
            dict(
                sign=sign,
                anchor_pair=anchor["anchor_pair"],
                anchor_value=anchor["anchor_value"],
                core_pairs=[list(pair) for pair in group_pairs],
                n_core_pairs=len(group_pairs),
            )
        )
    return region


def select_patches(
    system, delta, stem, matrix=None, min_core_pairs=None, min_patch_score=None
):
    frame = read_matrix(stem) if matrix is None else matrix
    values = frame.to_numpy()
    residues = frame.index.to_numpy(int)
    ii, jj = np.indices(values.shape)
    eligible = jj - ii >= MIN_SEPARATION
    cutoff = DELTA_THRESHOLD if delta else OCCUPANCY_THRESHOLD
    minimum_pairs = MIN_CORE_PAIRS if min_core_pairs is None else min_core_pairs
    minimum_score = MIN_PATCH_SCORE if min_patch_score is None else min_patch_score
    candidates = []
    for sign in [1, -1] if delta else [1]:
        active = eligible & (sign * values >= cutoff)
        # One-cell dilation joins patches separated by one grid cell. Membership
        # and ranking always use original threshold-passing cells, not the halo.
        support = binary_dilation(active, iterations=1) & (
            jj - ii >= MIN_SEPARATION - 1
        )
        components, number = label(support, structure=np.ones((3, 3), int))
        group = []
        for component in range(1, number + 1):
            members = np.argwhere(active & (components == component))
            if not len(members):
                continue
            pairs = [[int(residues[i]), int(residues[j])] for i, j in members]
            scores = np.array([sign * values[i, j] for i, j in members])
            peak = int(np.argmax(scores))
            group.append(
                dict(
                    system=system["key"],
                    map_stem=stem,
                    delta=delta,
                    sign=sign,
                    score=float(scores.sum()),
                    n_core_pairs=len(pairs),
                    core_pairs=pairs,
                    anchor_pair=pairs[peak],
                    anchor_value=float(sign * scores[peak]),
                    residue_i_start=min(a for a, b in pairs),
                    residue_i_end=max(a for a, b in pairs),
                    residue_j_start=min(b for a, b in pairs),
                    residue_j_end=max(b for a, b in pairs),
                    threshold=cutoff,
                    min_sequence_separation=MIN_SEPARATION,
                )
            )
        group.sort(key=lambda r: (-r["score"], r["anchor_pair"]))
        for rank, region in enumerate(group, 1):
            region["rank_within_sign"] = rank
            region["selected"] = (
                region["n_core_pairs"] >= minimum_pairs
                and region["score"] >= minimum_score
            )
            region["candidate_id"] = f"{'positive' if sign > 0 else 'negative'}_{rank}"
        candidates.extend(group)
    groups = [[r] for r in candidates if r["selected"]]
    # Recompute after every merge: its larger envelope can reach another region.
    while True:
        selected = [
            combine_patches(group, residues[0], residues[-1]) for group in groups
        ]
        merge = next(
            (
                (i, j)
                for i in range(len(selected))
                for j in range(i + 1, len(selected))
                if boxes_too_close(selected[i]["polygon"], selected[j]["polygon"])
            ),
            None,
        )
        if merge is None:
            break
        i, j = merge
        groups[i].extend(groups.pop(j))
    selected.sort(
        key=lambda r: (r["residue_i_start"], r["residue_j_start"], -r["sign"])
    )
    for number, region in enumerate(selected, 1):
        region["region_id"] = number
        for candidate in candidates:
            if candidate["candidate_id"] in region["merged_candidate_ids"]:
                candidate["region_id"] = number
    return selected, candidates


BASE = OUT / "intrachain_contacts/backbone"
DATA = BASE / "data"
TYPES = ["vdw", "hbbb", "hbsb", "hbss", "sb", "pc", "ps", "ts"]
CHANNELS = ["MC", "SC", "MC_SC"]
BACKBONE = {"N", "CA", "C", "O", "OXT", "OT1", "OT2"}


def atom_info(value):
    fields = value.split(":")
    return int(fields[2]), fields[3], fields[3] in BACKBONE


def event_channel(a, b):
    return "MC" if a[2] and b[2] else ("SC" if not a[2] and not b[2] else "MC_SC")


def read_existing(system):
    key, start = system["key"], system["start"]
    raw = OUT / f"data/getcontacts/{key}/contacts_0-400ns.tsv"
    signature = hashlib.sha256(raw.read_bytes()).hexdigest()
    cache = DATA / f"{key}_presence.npz"
    meta_path = DATA / f"{key}_checks.json"
    if cache.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["raw_sha256"] == signature and meta["backbone_names"] == sorted(
            BACKBONE
        ):
            return meta
    residues = np.arange(start, 141)
    n = len(residues)
    # One boolean per frame/residue pair/class, independent of atom or type multiplicity.
    flags = np.zeros((3, NFRAMES, n * n), dtype=bool)
    frequencies = Counter()

    rows_by_type = Counter()
    current = -1
    frame_events = set()
    infos = {}
    selected_frames = set()
    header = raw.open().readline().strip()
    if f"total_frames:{LAST + 1}" not in header:
        raise ValueError("Unexpected source frame metadata")

    def flush():
        if current < FIRST:
            return
        for kind, channel, i, j in frame_events:
            frequencies[(kind, channel, i, j)] += 1

    with raw.open() as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip().split("\t")
            frame, kind = int(fields[0]), fields[1]
            if not FIRST <= frame <= LAST:
                continue
            if kind not in TYPES:
                raise ValueError("Unexpected source interaction: " + kind)
            if frame != current:
                if frame < current:
                    raise ValueError("Source frames are unordered")
                flush()
                current = frame
                frame_events.clear()
                selected_frames.add(frame)
            atoms = []
            for value in fields[2:4]:
                if value not in infos:
                    infos[value] = atom_info(value)
                atoms.append(infos[value])
            a, b = atoms
            i, j = sorted([a[0], b[0]])
            if not start <= i < j <= 140:
                raise ValueError("Invalid residue mapping")
            if a[1].lstrip("0123456789").startswith("H") or b[1].lstrip(
                "0123456789"
            ).startswith("H"):
                raise ValueError("Expected heavy-atom contact endpoints")
            channel = event_channel(a, b)
            flags[
                CHANNELS.index(channel), frame - FIRST, (i - start) * n + j - start
            ] = True
            frame_events.add((kind, channel, i, j))
            rows_by_type[kind] += 1
    flush()
    csv_rows = [
        dict(
            system=key,
            interaction=kind,
            atom_class=channel,
            residue_i=i,
            residue_j=j,
            frames_present=count,
            total_frames=NFRAMES,
            probability=count / NFRAMES,
        )
        for (kind, channel, i, j), count in sorted(frequencies.items())
    ]
    pd.DataFrame(csv_rows).to_csv(
        DATA / f"{key}_by_type_pair_occupancy.csv", index=False
    )
    arrays = {"signature": np.array(signature)}
    counts = {
        "frame_zero_based": np.arange(FIRST, LAST + 1),
        "time_ns": np.arange(FIRST, LAST + 1) * DT,
    }
    union_rows = []
    for c, channel in enumerate(CHANNELS):
        flat = np.flatnonzero(flags[c].any(axis=0))
        pairs = np.c_[residues[flat // n], residues[flat % n]]
        presence = flags[c][:, flat]
        arrays[channel + "_pairs"] = pairs
        arrays[channel + "_presence"] = presence
        counts[channel] = presence.sum(axis=1)
        matrix = np.zeros((n, n))
        occupancy = presence.mean(axis=0)
        for (i, j), value, total in zip(pairs, occupancy, presence.sum(axis=0)):
            matrix[i - start, j - start] = matrix[j - start, i - start] = value
            # Union occupancy cannot exceed the sum or be less than any constituent type.
            per_type = [frequencies[(kind, channel, int(i), int(j))] for kind in TYPES]
            if not max(per_type) <= total <= sum(per_type):
                raise ValueError("Type union deduplication failed")
            union_rows.append(
                dict(
                    system=key,
                    atom_class=channel,
                    residue_i=i,
                    residue_j=j,
                    frames_present=int(total),
                    total_frames=NFRAMES,
                    probability=value,
                )
            )
        pd.DataFrame(matrix, index=residues, columns=residues).to_csv(
            DATA / f"{key}_{channel}_matrix.csv", index_label="residue"
        )
    np.savez_compressed(cache, **arrays)
    pd.DataFrame(counts).to_csv(DATA / f"{key}_per_frame_union_counts.csv", index=False)
    pd.DataFrame(union_rows).to_csv(
        DATA / f"{key}_union_pair_occupancy.csv", index=False
    )
    meta = dict(
        system=key,
        raw=str(raw),
        raw_sha256=signature,
        source_header=header,
        available_types=dict(rows_by_type),
        requested_type_hp_present=False,
        hp_supplement_used=False,
        backbone_names=sorted(BACKBONE),
        n_frames=NFRAMES,
        frames_with_source_events=len(selected_frames),
        zero_frames_preserved=True,
        type_union_bounds_checked=True,
        probabilities_normalized_by_all_frames=True,
    )
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(
        key + ": MC/SC union and per-type CSV complete", dict(rows_by_type), flush=True
    )
    return meta


def matrix(key, channel):
    return pd.read_csv(DATA / f"{key}_{channel}_matrix.csv", index_col=0)


def representative(key, region, tables, require_anchor):
    pairs, presence = tables[key]
    lookup = {pair: i for i, pair in enumerate(pairs)}
    flags = presence[:, [lookup[tuple(pair)] for pair in region["core_pairs"]]]
    anchor = presence[:, lookup[tuple(region["anchor_pair"])]]
    candidates = np.flatnonzero(anchor) if require_anchor else np.arange(NFRAMES)
    if not len(candidates):
        raise ValueError("No frame contains required anchor contact")
    target = flags[candidates].mean(axis=0)
    distance = np.mean((flags[candidates] - target) ** 2, axis=1)
    best = candidates[np.isclose(distance, distance.min(), atol=1e-12)]
    frame = int(best[np.argmin(np.abs(best - np.median(candidates)))]) + FIRST
    return dict(
        source_system=key,
        frame_zero_based=frame,
        time_ns=frame * DT,
        anchor_present=bool(anchor[frame - FIRST]),
        require_anchor=require_anchor,
        n_core_pairs_present=int(flags[frame - FIRST].sum()),
        core_pair_fraction_present=float(flags[frame - FIRST].mean()),
        fingerprint_distance_to_target=float(distance.min()),
        n_candidate_frames=len(candidates),
    )


DATA.mkdir(parents=True, exist_ok=True)
for system in SYSTEMS:
    k = system["key"]
    read_existing(system)
    selected, _ = select_patches(
        system, False, k, matrix=matrix(k, "MC"), min_core_pairs=1, min_patch_score=0
    )
    pd.DataFrame(
        [
            {"patch": i, "residue_i": a, "residue_j": b}
            for i, r in enumerate(selected, 1)
            for a, b in r["core_pairs"]
        ]
    ).to_csv(DATA / f"{k}_MC_hotspots.csv", index=False)

    with np.load(DATA / f"{k}_presence.npz") as z:
        table = {k: ([tuple(pair) for pair in z["MC_pairs"]], z["MC_presence"])}
        records = []
        for patch in selected:
            for group in patch["directional_groups"]:
                rec = representative(k, group, table, True)
                records.append(dict(region=patch["region_id"], **rec))
        pd.DataFrame(records).to_csv(DATA / f"{k}_representatives.csv", index=False)
