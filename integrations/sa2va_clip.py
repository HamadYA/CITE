"""Run the patched InternVL-based Sa2VA on one CITE selection and save full-video masks."""

import argparse
import json
from pathlib import Path


def load_example(args):
    """Resolve the original expression and the same frame ordering used by the selector."""
    with args.metadata.open() as stream:
        video = json.load(stream)["videos"][args.video_id]
    query = video["expressions"][args.expression_id]["exp"]
    with args.manifest.open() as stream:
        indices = json.load(stream)[args.video_id]["selected_frames"][args.expression_id]

    names = sorted(video["frames"])
    if (not isinstance(indices, list) or not 1 <= len(indices) <= 5
            or any(type(i) is not int or not 0 <= i < len(names) for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError(f"Expected one to five distinct, ordered frame positions, got {indices!r}")

    paths = []
    root = args.frames_root.resolve()
    for name in names:
        path = root / args.video_id / (name if Path(name).suffix else name + ".jpg")
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing frame beneath {root}: {path}")
        paths.append(path)
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("The metadata contains duplicate output frame names")
    return query, paths, indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-root", type=Path, required=True, help="Directory containing the video folders")
    parser.add_argument("--metadata", type=Path, required=True, help="RefVOS-style JSON containing a videos object")
    parser.add_argument("--manifest", type=Path, required=True, help="CITE selected_frames.json")
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--expression-id", required=True)
    parser.add_argument("--checkpoint", default="ByteDance/Sa2VA-4B")
    parser.add_argument("--revision", help="Optional Hugging Face checkpoint revision")
    parser.add_argument("--output", type=Path, help="Directory for the PNG masks of this expression")
    parser.add_argument("--check-inputs", action="store_true", help="Resolve the inputs and print the selected names")
    args = parser.parse_args()
    if not (args.check_inputs or args.output):
        parser.error("supply --output or --check-inputs")

    query, paths, indices = load_example(args)
    print(f"{args.video_id}/{args.expression_id} ({len(paths)} frames): {query}")
    print("Selected:", ", ".join(f"{i} ({paths[i].name})" for i in indices))
    if args.check_inputs:
        return

    import torch
    from PIL import Image
    from transformers import AutoTokenizer

    from projects.sa2va.hf.models.modeling_sa2va_chat import Sa2VAChatModel
    from projects.sa2va.evaluation.dataset.refVOS import SEG_PROMPT, SEG_PROMPT_QUESTION

    images = []
    for path in paths:
        with Image.open(path) as frame:
            if images and frame.size != images[0].size:
                raise ValueError(f"Frame dimensions changed at {path}")
            images.append(frame.convert("RGB"))
    model = Sa2VAChatModel.from_pretrained(
        args.checkpoint, revision=args.revision, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision, trust_remote_code=True)
    prompt = SEG_PROMPT_QUESTION if "?" in query else SEG_PROMPT
    with torch.inference_mode():
        result = model.predict_forward(
            video=images, text=prompt.format(query), tokenizer=tokenizer, selected_frame_indices=indices
        )
    masks = result["prediction_masks"]
    if not masks:
        raise RuntimeError(f"Sa2VA returned no segmentation mask. Response: {result['prediction']}")
    if len(masks[0]) != len(paths):
        raise RuntimeError(f"Expected masks for {len(paths)} frames, got {len(masks[0])}")
    args.output.mkdir(parents=True, exist_ok=True)
    for path, mask in zip(paths, masks[0]):
        Image.fromarray(mask.astype("uint8") * 255).save(args.output / (path.stem + ".png"))
    print(f"Wrote {len(paths)} masks to {args.output}")


if __name__ == "__main__":
    main()
