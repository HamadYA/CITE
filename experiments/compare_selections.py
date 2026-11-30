"""Compare five frame selectors with a saved RVOS frame manifest at K=5.

Install the selector with `python -m pip install -e .`, then see `--help`.
Each method is scored on the same expressions and the same original frame order.
The output measures agreement with historical selections, without running segmentation.
"""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from cite_kfs import ClipEncoder, prepare_video, select_frames
from cite_kfs.cli import DEFAULT_MODEL, IMAGE_SUFFIXES, _write_json


K = 5
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
METHODS = ("first5", "uniform5", "global_clip", "paper", "archive")


class SharedFactorEncoder:
    """Reuse a query's CLIP factor prompts when evaluating the second profile."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.prompts = None
        self.features = None

    def encode_texts(self, prompts):
        if prompts != self.prompts:
            self.features = self.encoder.encode_texts(prompts)
            self.prompts = list(prompts)
        return self.features


def load_json(path):
    contents = path.read_bytes()
    return json.loads(contents), hashlib.sha256(contents).hexdigest()


def frame_paths(root, video_id, names):
    if not video_id or Path(video_id).is_absolute() or ".." in Path(video_id).parts:
        raise ValueError(f"Invalid video ID {video_id!r}")
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError(f"Missing frame-name list for {video_id}")
    paths = []
    for name in sorted(names):
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid frame name {name!r} for {video_id}")
        path = root / video_id / name
        if not path.suffix:
            path = path.with_suffix(".jpg")
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            raise ValueError(f"Missing or unsupported frame: {path}")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate source frame in {video_id}")
    return paths


def check_selection(indices, length, label):
    if (not isinstance(indices, list) or len(indices) != min(K, length)
            or any(type(i) is not int or i < 0 or i >= length for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError(f"Invalid chronological five-frame selection at {label}: {indices!r}")


def score(rows):
    summary = {}
    for method in METHODS:
        exact = shared = slots = 0
        for row in rows:
            reference, selected = row["reference"], row[method]
            exact += int(selected == reference)
            shared += len(set(reference).intersection(selected))
            slots += len(reference)
        summary[method] = {
            "exact_matches": exact, "expressions": len(rows), "exact_rate": exact / len(rows),
            "shared_slots": shared, "total_slots": slots, "overlap_rate": shared / slots,
        }
    return summary


def compare(args):
    start = perf_counter()
    metadata, metadata_hash = load_json(args.metadata)
    reference, reference_hash = load_json(args.reference)
    videos = metadata["videos"]
    if not isinstance(videos, dict) or not isinstance(reference, dict) or set(videos) != set(reference):
        raise ValueError("Metadata and reference must describe the same set of video IDs.")
    if not 1 <= args.num_videos <= len(videos) or args.batch_size < 1:
        raise ValueError("The pilot size must fit the split and batch size must be positive.")
    pilot = sorted(videos, key=lambda vid: (hashlib.sha256(f"{args.seed}/{vid}".encode()).digest(), vid))
    pilot = pilot[:args.num_videos]
    if args.output.resolve() in {args.metadata.resolve(), args.reference.resolve()}:
        raise ValueError("Use a separate output path for the comparison report.")

    inputs = {}
    for vid in pilot:
        record = videos[vid]
        paths = frame_paths(args.frames, vid, record["frames"])
        queries = record["expressions"]
        saved = reference[vid]["selected_frames"]
        if not queries or set(queries) != set(saved):
            raise ValueError(f"Expression IDs differ or are empty for {vid}")
        for qid, query in queries.items():
            if not isinstance(query.get("exp"), str):
                raise ValueError(f"Invalid query for {vid}/{qid}")
            check_selection(saved[qid], len(paths), f"{vid}/{qid}/reference")
        inputs[vid] = (paths, queries, saved)

    then = perf_counter()
    encoder = ClipEncoder(args.model, device=args.device, revision=args.revision)
    elapsed = {"load_encoder": perf_counter() - then, "prepare_videos": 0.0,
               "global_clip": 0.0, "both_cite_profiles": 0.0}
    report_videos = {}
    all_rows = []
    for vid, (paths, queries, saved) in inputs.items():
        then = perf_counter()
        video = prepare_video(paths, encoder, batch_size=args.batch_size)
        elapsed["prepare_videos"] += perf_counter() - then
        count = min(K, len(paths))
        first = list(range(count))
        uniform = np.linspace(0, len(paths) - 1, count, dtype=int).tolist()
        factor_encoder = SharedFactorEncoder(encoder)
        rows = []
        for qid, query in sorted(queries.items()):
            then = perf_counter()
            text = query["exp"]
            similarities = video.embeddings @ encoder.encode_texts([text])[0]
            global_clip = sorted(np.argsort(-similarities, kind="stable")[:count].tolist())
            elapsed["global_clip"] += perf_counter() - then
            row = {"expression_id": qid, "reference": saved[qid],
                   "first5": first, "uniform5": uniform, "global_clip": global_clip}
            then = perf_counter()
            for profile in ("paper", "archive"):
                row[profile], _ = select_frames(video, text, factor_encoder, k=K, profile=profile)
            elapsed["both_cite_profiles"] += perf_counter() - then
            for method in METHODS:
                check_selection(row[method], len(paths), f"{vid}/{qid}/{method}")
            rows.append(row)
        all_rows.extend(rows)
        # Include the ordered filenames and image byte digests so a run can identify its inputs.
        report_videos[vid] = {
            "frames": [{"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
            "summary": score(rows), "rows": rows,
        }
    elapsed["total_before_report_write"] = perf_counter() - start
    return {
        "reference_sha256": reference_hash, "metadata_sha256": metadata_hash,
        "model": args.model, "revision": args.revision, "device": args.device, "batch_size": args.batch_size,
        "versions": {name: version(name) for name in ("torch", "transformers", "numpy", "Pillow")},
        "python": platform.python_version(), "k": K, "seed": args.seed, "population_videos": len(videos),
        "sampling_rule": "first N videos by ascending SHA-256(UTF-8(seed + '/' + video_id)); all expressions",
        "video_ids": pilot, "summary": score(all_rows), "seconds": elapsed, "videos": report_videos,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="Parent of per-video image directories")
    parser.add_argument("--metadata", type=Path, required=True, help="RVOS expression metadata")
    parser.add_argument("--reference", type=Path, required=True, help="Historical selected_frames manifest")
    parser.add_argument("--output", type=Path, required=True, help="Comparison report JSON")
    parser.add_argument("--num-videos", type=int, default=4)
    parser.add_argument("--seed", default="CITE-DAVIS-pilot-v1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=CLIP_REVISION)
    args = parser.parse_args()
    report = compare(args)
    _write_json(args.output, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
