"""Use patched Sa2VA to predict full-video masks for one expression or a whole split."""

import argparse
import json
from pathlib import Path


def frame_paths(root, video_id, names):
    root = root.resolve()
    paths = []
    for name in sorted(names):
        path = root / video_id / (name if Path(name).suffix else name + ".jpg")
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing frame beneath {root}: {path}")
        paths.append(path)
    if not paths or len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"Expected distinct frame names for {video_id}")
    return paths


def selected_videos(args):
    with args.metadata.open() as stream:
        videos = json.load(stream)["videos"]
    with args.manifest.open() as stream:
        manifest = json.load(stream)
    if args.all_expressions and (not videos or videos.keys() != manifest.keys()):
        raise ValueError("The split and the manifest must contain the same nonempty set of videos")

    for vid in sorted(videos) if args.all_expressions else [args.video_id]:
        video = videos[vid]
        expressions = video["expressions"]
        selections = manifest[vid]["selected_frames"]
        if args.all_expressions and (not expressions or expressions.keys() != selections.keys()):
            raise ValueError(f"Expected selections for all expressions in {vid}")
        paths = frame_paths(args.frames_root, vid, video["frames"])
        queries = []
        for eid in sorted(expressions) if args.all_expressions else [args.expression_id]:
            if args.all_expressions and any(Path(key).name != key or key in {"", ".", ".."} for key in (vid, eid)):
                raise ValueError(f"Expected directory names for video and expression IDs, got {vid!r}, {eid!r}")
            indices = selections[eid]
            if (not isinstance(indices, list) or not 1 <= len(indices) <= 5
                    or any(type(i) is not int or not 0 <= i < len(paths) for i in indices)
                    or indices != sorted(set(indices))):
                raise ValueError(f"{vid}/{eid}: expected one to five distinct, ordered frame positions, got {indices!r}")
            queries.append((eid, expressions[eid]["exp"], indices))
        yield vid, paths, queries


def load_frames(paths):
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as frame:
            if images and frame.size != images[0].size:
                raise ValueError(f"Frame dimensions changed at {path}")
            images.append(frame.convert("RGB"))
    return images


def infer(args, inputs):
    import torch
    from PIL import Image
    from transformers import AutoTokenizer

    from projects.sa2va.hf.models.modeling_sa2va_chat import Sa2VAChatModel
    from projects.sa2va.evaluation.dataset.refVOS import SEG_PROMPT, SEG_PROMPT_QUESTION

    torch.manual_seed(42)
    model = Sa2VAChatModel.from_pretrained(
        args.checkpoint, revision=args.revision, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision, trust_remote_code=True)
    with torch.inference_mode():
        for vid, paths, queries in inputs:
            images = load_frames(paths)
            for eid, query, indices in queries:
                prompt = SEG_PROMPT_QUESTION if "?" in query else SEG_PROMPT
                result = model.predict_forward(
                    video=images, text=prompt.format(query), tokenizer=tokenizer, selected_frame_indices=indices
                )
                masks = result["prediction_masks"]
                if len(masks):
                    if masks[0].shape != (len(paths), images[0].height, images[0].width):
                        raise RuntimeError(f"Unexpected mask dimensions for {vid}/{eid}: {masks[0].shape}")
                    frames = (Image.fromarray(mask.astype("uint8") * 255) for mask in masks[0])
                elif args.all_expressions:
                    # The Ref-DAVIS benchmark scores a missing segmentation response as background.
                    print(f"{vid}/{eid}: scoring an empty segmentation response as background", flush=True)
                    frames = (Image.new("L", image.size, 0) for image in images)
                else:
                    raise RuntimeError(f"Sa2VA returned no segmentation mask. Response: {result['prediction']}")
                dest = args.output / vid / eid if args.all_expressions else args.output
                dest.mkdir(parents=True, exist_ok=True)
                for path, mask_image in zip(paths, frames):
                    mask_image.save(dest / (path.stem + ".png"))
                print(f"Wrote {len(paths)} masks to {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-root", type=Path, required=True, help="Directory containing the video folders")
    parser.add_argument("--metadata", type=Path, required=True, help="RefVOS-style JSON containing a videos object")
    parser.add_argument("--manifest", type=Path, required=True, help="CITE selected_frames.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video-id")
    mode.add_argument("--all-expressions", action="store_true", help="Run every expression in the metadata")
    parser.add_argument("--expression-id", help="Required with --video-id")
    parser.add_argument("--checkpoint", default="ByteDance/Sa2VA-4B")
    parser.add_argument("--revision", help="Optional Hugging Face checkpoint revision")
    parser.add_argument("--output", type=Path, help="PNG directory, or root of <video>/<expression> for a split")
    parser.add_argument("--check-inputs", action="store_true", help="Resolve the inputs and print the selected names")
    args = parser.parse_args()
    if (args.video_id is None) != (args.expression_id is None):
        parser.error("supply --video-id and --expression-id together")
    if not (args.check_inputs or args.output):
        parser.error("supply --output or --check-inputs")

    inputs = list(selected_videos(args))
    if args.check_inputs or not args.all_expressions:
        for vid, paths, queries in inputs:
            for eid, query, indices in queries:
                print(f"{vid}/{eid} ({len(paths)} frames): {query}")
                print("Selected:", ", ".join(f"{i} ({paths[i].name})" for i in indices))
    if not args.check_inputs:
        infer(args, inputs)


if __name__ == "__main__":
    main()
