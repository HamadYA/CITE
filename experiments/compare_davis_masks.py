"""Score Ref-DAVIS PNGs against ground truth, with an optional archived Sa2VA comparison."""

import argparse
import csv
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from pycocotools import mask as coco

if __package__:
    from .rescore_davis import RLEUnpickler, validate_inputs
else:
    from rescore_davis import RLEUnpickler, validate_inputs


def percent_metrics(pairs):
    j, f = np.mean(pairs, axis=0) * 100
    return {"J": float(j), "F": float(f), "J&F": float((j + f) / 2)}


def validate_ground_truth(videos, ground_truth):
    """Check the full split and determine each video's dimensions from available annotations."""
    if not videos or not isinstance(ground_truth, dict):
        raise ValueError("Expected a nonempty metadata split and a ground-truth annotation dictionary")
    sizes = {}
    annotation_ids = set()
    for vid, video in videos.items():
        frames, expressions = video["frames"], video["expressions"]
        if not isinstance(frames, list) or not frames or len(set(frames)) != len(frames) or not expressions:
            raise ValueError(f"{vid}: expected distinct frames and at least one expression")
        size = None
        for eid, expression in expressions.items():
            for anno in expression["anno_id"]:
                aid = str(anno)
                annotation_ids.add(aid)
                track = ground_truth.get(aid)
                if not isinstance(track, list) or len(track) != len(frames):
                    raise ValueError(f"{vid}/{eid}: expected {len(frames)} ground-truth frames for annotation {aid}")
                for rle in filter(None, track):
                    dims = rle.get("size") if isinstance(rle, dict) else None
                    if (not isinstance(dims, list) or len(dims) != 2 or
                            any(type(n) is not int or n <= 0 for n in dims) or
                            not isinstance(rle.get("counts"), (bytes, str)) or not rle["counts"]):
                        raise ValueError(f"{vid}/{eid}: invalid ground-truth mask for annotation {aid}")
                    if size is not None and tuple(dims) != size:
                        raise ValueError(f"{vid}: inconsistent ground-truth dimensions")
                    size = tuple(dims)
        sizes[vid] = size
    if annotation_ids != ground_truth.keys():
        raise ValueError("Ground-truth annotation IDs differ from the IDs assigned by the full-split evaluator")
    return sizes


def compare_case(directory, video, expression, archived, ground_truth, eval_iou, eval_boundary, shape=None):
    names = [Path(stem).stem + ".png" for stem in video["frames"]]
    if len(set(names)) != len(names) or {p.name for p in directory.glob("*.png")} != set(names):
        raise ValueError(f"{directory} must contain one named PNG for every metadata frame")
    gt_masks = [ground_truth[str(anno)] for anno in expression["anno_id"]]
    fresh_scores, archive_scores, ious = [], [], []
    png_digest = hashlib.sha256()
    same_frames = both_empty = one_empty = pixels = changed = 0
    for i, name in enumerate(names):
        if archived is not None:
            old = coco.decode(archived["prediction_masks"][i]).astype(bool)
            shape = old.shape
        png = (directory / name).read_bytes()
        png_digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(png).digest())
        with Image.open(BytesIO(png)) as image:
            raw = np.asarray(image)
        if shape is None:
            shape = raw.shape  # A completely empty ground-truth video carries no RLE dimensions.
        if raw.ndim != 2 or raw.shape != shape or not np.isin(raw, [0, 1, 255]).all():
            raise ValueError(f"{directory / name} must be a binary, single-channel mask of shape {shape}")
        new = raw != 0
        target = np.zeros(shape, dtype=bool)
        for track in gt_masks:
            if track[i]:
                target |= coco.decode(track[i]).astype(bool)
        # The official J assigns 1 to two empty masks. Its F uses a 0.008-diagonal boundary tolerance.
        with np.errstate(invalid="ignore", divide="ignore"):
            fresh_scores.append((eval_iou(target, new), eval_boundary(target, new)))
            if archived is None:
                continue
            archive_scores.append((eval_iou(target, old), eval_boundary(target, old)))
        union = int(np.count_nonzero(new | old))
        intersection = int(np.count_nonzero(new & old))
        diff = union - intersection
        ious.append(intersection / union if union else 1.0)
        same_frames += int(diff == 0)
        both_empty += int(union == 0)
        one_empty += int(new.any() != old.any())
        changed += diff
        pixels += old.size
    row = {
        "frames": len(names), "ordered_pngs_sha256": png_digest.hexdigest(),
        "new_vs_gt_percent": percent_metrics(fresh_scores),
    }
    if archived is not None:
        row["archive_vs_gt_percent"] = percent_metrics(archive_scores)
        row["new_vs_archive"] = {
            "exact_frames": same_frames, "frame_pairs": len(names), "equal_pixels": pixels - changed,
            "total_pixels": pixels, "pixel_agreement_fraction": 1 - changed / pixels,
            "mean_frame_iou": float(np.mean(ious)), "both_empty_frames": both_empty,
            "one_empty_frames": one_empty,
        }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path, help="Complete validation expression metadata")
    parser.add_argument("--ground-truth", required=True, type=Path, help="Validation mask_dict.pkl")
    parser.add_argument("--predictions", type=Path, help="Compare against a full archived Sa2VA results.json")
    parser.add_argument("--png-root", required=True, type=Path, help="Root of <video>/<expression>/<frame>.png")
    cases = parser.add_mutually_exclusive_group(required=True)
    cases.add_argument("--case", action="append", help="Video/expression to evaluate; repeat for multiple cases")
    cases.add_argument("--manifest", type=Path, help="Selected frame manifest identifying the cases to score")
    parser.add_argument("--archive-audit", type=Path, help="Optional per_expression.csv from rescore_davis.py")
    parser.add_argument("--sa2va", type=Path, default=Path(__file__).resolve().parents[1] / "third_party/Sa2VA")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.archive_audit and not args.predictions:
        parser.error("--archive-audit requires --predictions")
    sys.path.insert(0, str(args.sa2va.resolve()))
    import cv2
    from third_parts.revos.utils.metircs import db_eval_boundary, db_eval_iou
    from tools.eval.eval_davis import get_meta_exp

    cv2.setNumThreads(1)
    videos = get_meta_exp(args.metadata)  # Annotation indices are assigned across the entire split.
    with args.ground_truth.open("rb") as stream:
        gt = RLEUnpickler(stream).load()
    predictions, sizes = None, {}
    if args.predictions:
        predictions = json.loads(args.predictions.read_bytes())
        known = set(validate_inputs(videos, predictions, gt))
    else:
        sizes = validate_ground_truth(videos, gt)
        known = {(vid, eid) for vid, video in videos.items() for eid in video["expressions"]}
    if args.manifest:
        manifest = json.loads(args.manifest.read_bytes())
        keys = [(vid, eid) for vid, entry in manifest.items() for eid in entry["selected_frames"]]
    else:
        keys = [tuple(case.rsplit("/", 1)) for case in args.case]
    if not keys or len(set(keys)) != len(keys) or not set(keys).issubset(known):
        parser.error("Expected distinct video/expression pairs present in the validation metadata")
    audit = {}
    if args.archive_audit:
        with args.archive_audit.open(newline="") as stream:
            audit = {(r["video_id"], r["expression_id"]): r for r in csv.DictReader(stream)}

    rows = []
    for vid, eid in sorted(keys):
        directory = args.png_root / vid / eid
        archive = predictions[vid][eid] if predictions is not None else None
        row = compare_case(directory, videos[vid], videos[vid]["expressions"][eid], archive,
                           gt, db_eval_iou, db_eval_boundary, sizes.get(vid))
        if args.manifest:
            selected = manifest[vid]["selected_frames"][eid]
            if (not isinstance(selected, list) or not 1 <= len(selected) <= 5
                    or any(type(i) is not int or not 0 <= i < row["frames"] for i in selected)
                    or selected != sorted(set(selected))):
                raise ValueError(f"Invalid selection for {vid}/{eid}")
            row["manifest_indices"] = selected
        if archive is not None:
            row["archived_indices"] = archive.get("selected_fids")
        if args.archive_audit:
            record = audit[vid, eid]
            scores = row["archive_vs_gt_percent"]
            expected = [100 * float(record[key]) for key in ("J_fraction", "F_fraction")]
            if int(record["frames"]) != row["frames"] or not np.allclose(
                [scores["J"], scores["F"]], expected, rtol=0.0, atol=1e-9,
            ):
                raise ValueError(f"Reference evaluator scores disagree for {vid}/{eid}")
        rows.append({"video_id": vid, "expression_id": eid, **row})

    report = {"expressions": len(rows), "per_expression": rows}
    groups = ["new_vs_gt_percent"]
    if predictions is not None:
        groups.append("archive_vs_gt_percent")
        agreement = [r["new_vs_archive"] for r in rows]
        totals = {k: sum(a[k] for a in agreement) for k in
                  ("exact_frames", "frame_pairs", "equal_pixels", "total_pixels", "both_empty_frames", "one_empty_frames")}
        totals["pixel_agreement_fraction"] = totals["equal_pixels"] / totals["total_pixels"]
        totals["mean_frame_iou"] = sum(a["mean_frame_iou"] * a["frame_pairs"] for a in agreement) / totals["frame_pairs"]
        report["new_vs_archive"] = totals
        report["agreement_iou"] = "Mean over frame/expression pairs; both empty = 1, exactly one empty = 0."
    for group in groups:
        report[group] = {m: float(np.mean([r[group][m] for r in rows])) for m in ("J", "F", "J&F")}
    report["aggregation"] = "GT metrics average frames within each expression, then weight expressions equally."
    sources = {"metadata": args.metadata, "ground_truth": args.ground_truth,
               "sa2va_metrics": args.sa2va / "third_parts/revos/utils/metircs.py"}
    if args.predictions:
        sources["predictions"] = args.predictions
    if args.manifest:
        sources["manifest"] = args.manifest
    if args.archive_audit:
        sources["archive_audit"] = args.archive_audit
    report["input_sha256"] = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in sources.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temp.replace(args.output)
        finally:
            temp.unlink(missing_ok=True)
    print(f"{len(rows)} expressions, {sum(r['frames'] for r in rows)} frames; new vs GT: {report['new_vs_gt_percent']}")


if __name__ == "__main__":
    main()
