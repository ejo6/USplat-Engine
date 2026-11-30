"""S2 Masks (PRD §7.2, ticket A-01 / KAN-36).

SAM 3 video segmentation of every mover named in --prompts ("person" plus e.g. "dog,car"):
  in : work/<id>/S0/frames/*.jpg           (K-01)
  out: work/<id>/S2/masks/o<objId>/<frame>.png   per-instance mask, only frames where visible
       work/<id>/S2/masks/union/<frame>.png      every frame, all movers, dilated (255 = mover)
       work/<id>/S2/tracks.json                  instance ids, labels, visible ranges, boxes
  <frame> is the source frame's filename stem; frame numbers in tracks.json are 0-based sorted indices.
Run in the `sam3` env:  python pipeline/s2_masks.py --work work/<youtubeId>
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

# Less fragmentation on long clips with many objects (KAN-76). Must be set before CUDA initialises.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

STAGE = "S2"
KEEP_FRAMES = 32  # tracker look-back kept in the session (>= num_maskmem and max object pointers)
# Frames per SAM 3 session. The session holds every preprocessed frame in RAM: 1800 frames (60 s) went past the
# A40 pod's 50 GB container limit and was OOM-killed; 1111 frames fit. Ids are per chunk (offset by 1000 * chunk);
# link_tracks joins a person crossing the boundary back into one track.
CHUNK_FRAMES = 900
# SAM 3 gives one person several ids: it loses them and picks them up again (IMG_6723: off the right edge at frame
# 862, back in at 910), or flips between two ids (o4/o5, on screen together only in 22 handoff frames). Each id
# became a person, doubling avatars. link_tracks joins them (never two tracks on screen together apart):
MAX_GAP = 60  # frames: one track ends and another starts this soon after, at the same place or through the same edge
SAME_IOU = 0.3  # median box IoU over shared frames above which two tracks on screen together are one person
EDGE_PX = 4  # a box this close to the image border touches that edge
MODEL_ID = "facebook/sam3"


def progress(pct, eta=None):
    print(json.dumps({"stage": STAGE, "pct": round(pct, 1), "eta": eta}), flush=True)


def load_prompts(spec):
    """'person,dog' -> {"person": "person", "dog": "other"}. "person" is always prompted; only it becomes a body."""
    prompts = {"person": "person"}
    for noun in spec.split(","):
        if noun := noun.strip().lower():
            prompts.setdefault(noun, "other")
    return prompts


def to_ranges(frames):
    """Sorted frame indices -> inclusive [[start, end], ...] runs."""
    ranges = []
    for f in frames:
        if ranges and f == ranges[-1][1] + 1:
            ranges[-1][1] = f
        else:
            ranges.append([f, f])
    return ranges


def iou(a, b):
    """IoU of two [x0, y0, x1, y1] boxes."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def edges(box, width, height):
    """The image edges an [x0, y0, x1, y1] box touches."""
    x0, y0, x1, y1 = box
    return {e for e, hit in (("left", x0 <= EDGE_PX), ("right", x1 >= width - EDGE_PX), ("top", y0 <= EDGE_PX),
                             ("bottom", y1 >= height - EDGE_PX)) if hit}


def link_tracks(tracks, width, height):
    """Join, in place, tracks of one prompt that are one person: on screen together with overlapping boxes (median
    IoU >= SAME_IOU), or one ending and the other starting within MAX_GAP frames near the same spot (centre shift up
    to a box height) or through the same image edge. Groups never join if two of their tracks are on screen together
    apart. The longest track of a group keeps its id (and its box on shared frames). Returns {kept: [merged ids]}."""
    boxes = {g: {b[0]: b[1:] for b in t["boxes"]} for g, t in tracks.items()}

    def overlap(a, b):
        shared = boxes[a].keys() & boxes[b].keys()
        return float(np.median([iou(boxes[a][f], boxes[b][f]) for f in shared])) if shared else None

    candidates = []  # (shared frames first, then shorter gaps first, a, b)
    ids = sorted(tracks)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if tracks[a]["prompt"] != tracks[b]["prompt"]:
                continue
            o = overlap(a, b)
            if o is not None:
                if o >= SAME_IOU:
                    candidates.append((0, a, b))
                continue
            for x, y in ((a, b), (b, a)):
                for _, end in to_ranges(sorted(boxes[x])):
                    for start, _ in to_ranges(sorted(boxes[y])):
                        if 0 < start - end <= MAX_GAP:
                            p, q = boxes[x][end], boxes[y][start]
                            near = np.hypot((p[0] + p[2] - q[0] - q[2]) / 2, (p[1] + p[3] - q[1] - q[3]) / 2) <= max(
                                p[3] - p[1], q[3] - q[1])
                            if near or edges(p, width, height) & edges(q, width, height):
                                candidates.append((start - end, a, b))

    group = {g: [g] for g in ids}
    root = {g: g for g in ids}
    for _, a, b in sorted(candidates):
        ra, rb = root[a], root[b]
        if ra == rb or any((o := overlap(x, y)) is not None and o < SAME_IOU for x in group[ra] for y in group[rb]):
            continue
        for g in group[rb]:
            root[g] = ra
        group[ra] += group.pop(rb)

    merged = {}
    for members in group.values():
        if len(members) == 1:
            continue
        keep = max(members, key=lambda g: len(tracks[g]["frames"]))
        rows = {f: (box, sc) for f, box, sc in zip(tracks[keep]["frames"], tracks[keep]["boxes"], tracks[keep]["scores"])}
        for g in members:
            if g != keep:
                for f, box, sc in zip(tracks[g]["frames"], tracks[g]["boxes"], tracks[g]["scores"]):
                    rows.setdefault(f, (box, sc))
                del tracks[g]
        frames = sorted(rows)
        tracks[keep].update(frames=frames, boxes=[rows[f][0] for f in frames], scores=[rows[f][1] for f in frames])
        merged[keep] = [g for g in members if g != keep]
    return merged


def dilate(mask, px):
    """Bool HxW tensor grown by px pixels (square kernel)."""
    if px <= 0:
        return mask
    return F.max_pool2d(mask[None, None].float(), 2 * px + 1, stride=1, padding=px)[0, 0] > 0


def save_mask(mask, path):
    Image.fromarray(mask.cpu().numpy().astype(np.uint8) * 255).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path, help="work/<youtubeId>")
    ap.add_argument("--dilate", type=int, default=15, help="union mask dilation in px (PRD: 10-20)")
    ap.add_argument("--min-frames", type=int, default=10, help="drop instances visible fewer frames (still in union)")
    ap.add_argument("--max-objects", type=int, default=20,
                    help="cap on tracked objects; SAM 3 keeps the highest-scoring detections (KAN-76: crowds OOM)")
    ap.add_argument("--prompts", default="person", help="comma-separated movers to mask, e.g. person,dog,car")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = args.work / "S2"
    if (out / "tracks.json").exists() and not args.force:
        progress(100)
        return

    frame_paths = sorted((args.work / "S0" / "frames").glob("*.jpg"))
    if not frame_paths:
        sys.exit(f"no frames in {args.work / 'S0' / 'frames'}")
    width, height = Image.open(frame_paths[0]).size
    prompts = load_prompts(args.prompts)

    from transformers import Sam3VideoModel, Sam3VideoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Sam3VideoModel.from_pretrained(MODEL_ID).to(device, dtype=dtype)
    # Default is 10000 (no cap): a crowd makes the per-frame N x N mask IoU and tracker state blow GPU memory.
    model.max_num_objects = args.max_objects
    processor = Sam3VideoProcessor.from_pretrained(MODEL_ID)

    if out.exists():
        shutil.rmtree(out)
    union_dir = out / "masks" / "union"
    union_dir.mkdir(parents=True)

    tracks = {}  # objId -> {prompt, frames, boxes, scores}
    n, t0, done = len(frame_paths), time.time(), 0
    for k, start in enumerate(range(0, n, CHUNK_FRAMES)):
        chunk = frame_paths[start:start + CHUNK_FRAMES]
        # Frames and per-frame tracker state live on CPU so a long chunk doesn't fill GPU memory.
        session = processor.init_video_session(
            video=[Image.open(p).convert("RGB") for p in chunk], inference_device=device, processing_device="cpu",
            video_storage_device="cpu", inference_state_device="cpu", dtype=dtype,
        )
        session = processor.add_text_prompt(inference_session=session, text=list(prompts))
        with torch.inference_mode():
            for mo in model.propagate_in_video_iterator(inference_session=session):
                o = processor.postprocess_outputs(session, mo)
                f = start + mo.frame_idx
                # The tracker only reads back num_maskmem frames and 16 object pointers; drop older non-conditioning
                # outputs or state grows with clip length (KAN-76: 1800 frames OOM'd a 44 GB A40 at 80%).
                for per_obj in session.output_dict_per_obj.values():
                    past = per_obj["non_cond_frame_outputs"]
                    for old in [old for old in past if old < mo.frame_idx - KEEP_FRAMES]:
                        del past[old]
                png = frame_paths[f].stem + ".png"  # same name as the source frame, whatever S0's numbering
                prompt_of = {oid: p for p, ids in o["prompt_to_obj_ids"].items() for oid in ids}
                masks = o["masks"]
                union = masks.any(0) if len(masks) else torch.zeros(height, width, dtype=torch.bool)
                save_mask(dilate(union.to(device), args.dilate), union_dir / png)
                for oid, m, box, score in zip(o["object_ids"].tolist(), masks, o["boxes"].tolist(),
                                              o["scores"].tolist()):
                    gid = oid + 1000 * k
                    t = tracks.setdefault(gid, {"prompt": prompt_of.get(oid), "frames": [], "boxes": [], "scores": []})
                    t["frames"].append(f)
                    t["boxes"].append([f] + [round(v, 1) for v in box])
                    t["scores"].append(score)
                    inst_dir = out / "masks" / f"o{gid}"
                    inst_dir.mkdir(exist_ok=True)
                    save_mask(m, inst_dir / png)
                done += 1
                if done % 30 == 1:
                    progress(100 * done / n, round((time.time() - t0) / done * (n - done)))
        del session
        if device == "cuda":
            torch.cuda.empty_cache()

    for keep, others in link_tracks(tracks, width, height).items():
        for g in others:  # masks of frames the kept track lacks move over; shared frames keep the kept track's
            for png in (out / "masks" / f"o{g}").iterdir():
                if not (out / "masks" / f"o{keep}" / png.name).exists():
                    png.replace(out / "masks" / f"o{keep}" / png.name)
            shutil.rmtree(out / "masks" / f"o{g}")
        print(f"S2: o{keep} <- " + ", ".join(f"o{g}" for g in others), file=sys.stderr)

    instances = []
    for oid, t in sorted(tracks.items()):
        if len(t["frames"]) < args.min_frames:  # flicker/false positive; union already covers it
            shutil.rmtree(out / "masks" / f"o{oid}")
            continue
        instances.append({
            "id": f"o{oid}",
            "prompt": t["prompt"],
            "label": "person" if prompts.get(t["prompt"]) == "person" else "other",
            "visible": to_ranges(sorted(t["frames"])),
            "boxes": t["boxes"],  # [frame, x0, y0, x1, y1] in video pixels
            "meanScore": round(float(np.mean(t["scores"])), 3),
        })
    (out / "tracks.json").write_text(json.dumps({
        "width": width, "height": height, "frameCount": n,
        "dilatePx": args.dilate, "maxObjects": args.max_objects, "prompts": prompts, "instances": instances,
    }))
    progress(100, 0)


if __name__ == "__main__":
    main()
