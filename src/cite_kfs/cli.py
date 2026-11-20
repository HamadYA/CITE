"""Read frame directories or RVOS metadata and write per-expression manifests."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .encoder import ClipEncoder, prepare_video
from .selector import PROFILES, select_frames

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_MODEL = "openai/clip-vit-large-patch14"


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _parser():
    parser = argparse.ArgumentParser(
        prog="cite-select", description="Select query-conditioned reasoning frames for RVOS.",
    )
    parser.add_argument("--frames", type=Path, required=True,
                        help="Single frame directory, or parent of dataset video directories.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--query", help="Select frames for this expression in a single directory.")
    inputs.add_argument("--metadata", type=Path, help="RVOS JSON with videos, frame names and expressions.")
    parser.add_argument("--video-id", help="Single-query video key. Defaults to the frame directory name.")
    parser.add_argument("--expression-id", help="Single-query expression key. Defaults to 0.")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the frame manifest JSON.")
    parser.add_argument("--debug", type=Path, help="Write frame names, factors, candidates and decisions to JSON.")
    parser.add_argument("--profile", choices=PROFILES, default="paper", help="Selector settings (default: paper).")
    parser.add_argument("--k", type=_positive_int, default=5, help="Frame budget per expression (default: 5).")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"CLIP model ID or local snapshot (default: {DEFAULT_MODEL}).")
    parser.add_argument("--revision", help="Hugging Face revision for the model and processor.")
    parser.add_argument("--device", help="Torch device, e.g. cpu or cuda:0. Defaults to CUDA when available.")
    parser.add_argument("--batch-size", type=_positive_int, default=32, help="Image batch size (default: 32).")
    return parser


def _video_inputs(args):
    if not args.frames.is_dir():
        raise ValueError(f"Missing frame directory: {args.frames}")
    if args.metadata is None:
        paths = sorted(p for p in args.frames.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"No supported frame images in {args.frames}")
        video_id = args.video_id if args.video_id is not None else args.frames.resolve().name
        exp_id = args.expression_id if args.expression_id is not None else "0"
        yield video_id, paths, {exp_id: args.query}
        return

    with args.metadata.open(encoding="utf-8") as source:
        metadata = json.load(source)
    videos = metadata.get("videos") if isinstance(metadata, dict) else None
    if not isinstance(videos, dict) or not videos:
        raise ValueError("Metadata must have a nonempty 'videos' object.")
    for video_id, record in sorted(videos.items()):
        if not video_id or Path(video_id).is_absolute() or ".." in Path(video_id).parts:
            raise ValueError(f"Expected a relative video ID, got {video_id!r}.")
        if not isinstance(record, dict):
            raise ValueError(f"Video {video_id!r} must be an object with frames and expressions.")
        names = record.get("frames")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
            raise ValueError(f"Video {video_id!r} must have a nonempty list of frame names.")
        paths = []
        for name in sorted(names):
            if Path(name).name != name or name in {".", ".."}:
                raise ValueError(f"Invalid frame name {name!r} for {video_id!r}.")
            path = args.frames / video_id / name
            if not path.suffix:
                path = path.with_suffix(".jpg")
            if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
                raise ValueError(f"Missing or unsupported frame image: {path}")
            paths.append(path)
        if len(set(paths)) != len(paths):
            raise ValueError(f"Duplicate source frame in {video_id!r}.")
        source_queries = record.get("expressions")
        if not isinstance(source_queries, dict) or not source_queries:
            raise ValueError(f"Video {video_id!r} must have a nonempty 'expressions' object.")
        queries = {}
        for exp_id, entry in sorted(source_queries.items()):
            if not isinstance(entry, dict) or not isinstance(entry.get("exp"), str):
                raise ValueError(f"Missing expression string for {video_id!r}/{exp_id!r}.")
            queries[exp_id] = entry["exp"]
        yield video_id, paths, queries


def _write_json(path, data):
    """Publish a complete file even if inference or serialization is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(data, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.metadata and (args.video_id is not None or args.expression_id is not None):
        parser.error("--video-id and --expression-id apply only to --query.")
    destinations = [p.resolve() for p in (args.output, args.debug, args.metadata) if p is not None]
    if len(destinations) != len(set(destinations)):
        parser.error("--metadata, --output and --debug must refer to different files.")
    encoder = None
    manifest = {}
    trace = {}
    try:
        for video_id, paths, queries in _video_inputs(args):
            if encoder is None:
                encoder = ClipEncoder(args.model, device=args.device, revision=args.revision)
            video = prepare_video(paths, encoder, batch_size=args.batch_size)
            selections = {}
            details = {}
            for exp_id, query in queries.items():
                indices, detail = select_frames(
                    video, query, encoder, k=args.k, profile=args.profile, debug=bool(args.debug),
                )
                selections[exp_id] = indices
                if args.debug:
                    detail["selected_frames"] = indices
                    details[exp_id] = detail
            manifest[video_id] = {"selected_frames": selections}
            if args.debug:
                trace[video_id] = {"frames": [p.name for p in paths], "expressions": details}
        if args.debug:
            _write_json(args.debug, {
                "profile": args.profile, "k": args.k, "model": args.model,
                "revision": args.revision or getattr(encoder.model.config, "_commit_hash", None),
                "videos": trace,
            })
        _write_json(args.output, manifest)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Wrote selections for {len(manifest)} video(s) to {args.output}")
