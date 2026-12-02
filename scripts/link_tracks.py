"""Link ground-truth boxes of consecutive 1 fps frames into vehicle tracks.

Needed for "time to first detection": each track is one physical vehicle. Linking is greedy,
by distance between the box centre predicted from the track's last motion and the new box,
gated by box size. The result is written to evaluation/tracks_gt.csv with columns
clip, frame_id, box (1-based line in the label file), track_id.

The automatic linking is used for the Mixkit clip, where vehicles move a few pixels per
second; its 14 tracks were checked against the frames. In the Pexels clip oncoming vehicles
cross the whole frame in 3-4 s, which breaks the gating, so its 13 tracks were assigned by
hand: PEXELS_TRACKS lists the approximate box centre of every vehicle in every frame and each
labelled box takes the track of the nearest listed centre.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS = {
    "pexels_32179597": {"gt": ROOT / "evaluation" / "labels_gt", "size": (2160, 3840), "gate": 2.2},
    "mixkit_41389": {"gt": ROOT / "evaluation" / "far_clip" / "labels_gt", "size": (3840, 2160), "gate": 2.5},
}
# track_id: {frame index: (cx, cy) in source pixels}
PEXELS_TRACKS = {
    1: {0: (994, 2119), 1: (979, 2150), 2: (980, 2186), 3: (976, 2220), 4: (971, 2253), 5: (972, 2264),
        6: (973, 2287), 7: (976, 2312), 8: (981, 2332), 9: (985, 2350), 10: (1004, 2382), 11: (1014, 2402),
        12: (1020, 2413), 13: (1029, 2425), 14: (1040, 2423), 15: (1050, 2454), 16: (1060, 2485),
        17: (1061, 2449), 18: (1050, 2318), 19: (1037, 2228), 20: (1024, 2168), 21: (1016, 2127),
        22: (1011, 2071), 23: (1006, 1988), 24: (1005, 2002), 25: (1002, 2023), 26: (990, 1996),
        27: (998, 2031), 28: (1009, 2063), 29: (1020, 2100), 30: (1027, 2146)},  # red car the drone follows
    2: {0: (1382, 319), 1: (1371, 799), 2: (1382, 1358), 3: (1422, 1962), 4: (1488, 2647), 5: (1602, 3424)},  # box truck
    3: {2: (490, 354), 3: (453, 1253), 4: (430, 2375), 5: (445, 3766)},  # blue car, left road
    4: {5: (376, 478), 6: (376, 1171), 7: (398, 1882), 8: (410, 2744), 9: (405, 3727)},  # red pickup, left road
    5: {4: (1185, 169), 5: (1206, 604), 6: (1256, 1076), 7: (1320, 1590), 8: (1408, 2184), 9: (1515, 2892),
        10: (1634, 3666)},  # dark red car
    6: {5: (1171, 300), 6: (1208, 738), 7: (1270, 1216), 8: (1348, 1754), 9: (1449, 2391), 10: (1564, 3164)},  # white car
    7: {9: (424, 235), 10: (461, 1399), 11: (485, 2932)},  # silver car, left road
    8: {16: (1148, 3783), 17: (1121, 3628), 18: (1098, 3410), 19: (1078, 3426), 20: (1070, 3546),
        21: (1054, 3652), 22: (1062, 3674), 23: (1068, 3654), 24: (1078, 3716), 25: (1101, 3737),
        26: (1078, 3702), 27: (1086, 3732), 28: (1094, 3748)},  # orange car behind the red one
    9: {20: (461, 101), 21: (432, 1025), 22: (388, 2258), 23: (323, 3781)},  # red car, left road
    10: {28: (156, 337), 29: (126, 849), 30: (77, 1458)},  # dark car, left road
    11: {29: (311, 568), 30: (246, 1896)},  # motorcycle
    12: {29: (528, 127), 30: (523, 1313)},  # second red pickup
    13: {30: (30, 122)},  # vehicle entering at the top-left corner
}


def link_by_points(clip, cfg, tracks):
    rows = []
    for path in sorted(p for p in cfg["gt"].glob("*.txt") if p.name != "classes.txt"):
        t = int(path.stem.split("_")[-1])
        for bi, (x, y, w, h) in enumerate(read(path, cfg["size"])):
            dist, track_id = min(((x - px) ** 2 + (y - py) ** 2, tid)
                                 for tid, points in tracks.items() if t in points
                                 for px, py in [points[t]])
            if dist ** 0.5 > 60:
                raise ValueError(f"{path.stem} box {bi + 1}: no listed track within 60 px")
            rows.append({"clip": clip, "frame_id": path.stem, "box": bi + 1, "track_id": track_id})
    return rows


def read(path, size):
    width, height = size
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        p = line.split()
        if p:
            boxes.append((float(p[1]) * width, float(p[2]) * height, float(p[3]) * width, float(p[4]) * height))
    return boxes


def link(clip, cfg):
    files = sorted(p for p in cfg["gt"].glob("*.txt") if p.name != "classes.txt")
    tracks = []  # each: {"id", "last": (x, y, w, h), "vel": (dx, dy), "t": frame index}
    rows = []
    next_id = 1
    for path in files:
        t = int(path.stem.split("_")[-1])
        boxes = read(path, cfg["size"])
        candidates = []
        for ti, track in enumerate(tracks):
            if t - track["t"] > 2:  # allow one missing frame
                continue
            gap = t - track["t"]
            px = track["last"][0] + track["vel"][0] * gap
            py = track["last"][1] + track["vel"][1] * gap
            for bi, (x, y, w, h) in enumerate(boxes):
                size = max(w, h, track["last"][2], track["last"][3])
                ratio = (w * h) / max(track["last"][2] * track["last"][3], 1e-6)
                dist = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
                if dist <= cfg["gate"] * size * gap + 40 and 0.3 <= ratio <= 3.5:
                    candidates.append((dist / size, ti, bi))
        assigned_tracks, assigned_boxes, match = set(), set(), {}
        for _, ti, bi in sorted(candidates):
            if ti in assigned_tracks or bi in assigned_boxes:
                continue
            assigned_tracks.add(ti)
            assigned_boxes.add(bi)
            match[bi] = ti
        for bi, box in enumerate(boxes):
            if bi in match:
                track = tracks[match[bi]]
                gap = t - track["t"]
                track["vel"] = ((box[0] - track["last"][0]) / gap, (box[1] - track["last"][1]) / gap)
                track["last"], track["t"] = box, t
            else:
                track = {"id": next_id, "last": box, "vel": (0.0, 0.0), "t": t}
                next_id += 1
                tracks.append(track)
            rows.append({"clip": clip, "frame_id": path.stem, "box": bi + 1, "track_id": track["id"]})
    return rows


def main():
    rows = []
    for clip, cfg in CLIPS.items():
        clip_rows = link_by_points(clip, cfg, PEXELS_TRACKS) if clip == "pexels_32179597" else link(clip, cfg)
        rows += clip_rows
        ids = sorted({r["track_id"] for r in clip_rows})
        print(f"{clip}: {len(clip_rows)} boxes in {len(ids)} tracks")
        for track_id in ids:
            frames = [f"{r['frame_id'].split('_')[-1]}#{r['box']}" for r in clip_rows if r["track_id"] == track_id]
            print(f"  track {track_id}: " + " ".join(frames))
    out = ROOT / "evaluation" / "tracks_gt.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["clip", "frame_id", "box", "track_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
