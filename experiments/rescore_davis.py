"""Recompute Ref-DAVIS17 J and F from saved Sa2VA-format COCO RLE predictions."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import pickle
import queue
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


class RLEUnpickler(pickle.Unpickler):
    """The official mask dictionary contains only primitive Python types."""

    def find_class(self, module, name):
        raise ValueError(f"Unexpected class {module}.{name} in the RLE dictionary")


def validate_inputs(videos, predictions, ground_truth):
    """Check the complete split before decoding or averaging any masks."""
    if not videos or not isinstance(predictions, dict) or predictions.keys() != videos.keys():
        raise ValueError("Prediction video IDs must cover the complete, nonempty metadata split")
    if not isinstance(ground_truth, dict):
        raise ValueError("Ground truth must be a dictionary of annotation IDs to frame masks")
    keys = []
    used_annotations = set()
    for vid, video in videos.items():
        frames, expressions = video["frames"], video["expressions"]
        records = predictions[vid]
        if not isinstance(frames, list) or not frames or len(set(frames)) != len(frames):
            raise ValueError(f"{vid}: metadata must name distinct source frames")
        if not expressions or not isinstance(records, dict) or records.keys() != expressions.keys():
            raise ValueError(f"{vid}: expected frames and a prediction for every expression")
        for eid, expression in expressions.items():
            record = records[eid]
            if not isinstance(record, dict) or (record.get("video_id"), record.get("exp_id")) != (vid, eid):
                raise ValueError(f"{vid}/{eid}: prediction record or its IDs do not match the metadata")
            if record.get("frames") != frames:
                raise ValueError(f"{vid}/{eid}: prediction IDs or ordered frame names differ from metadata")
            masks = record.get("prediction_masks")
            if not isinstance(masks, list) or len(masks) != len(frames):
                raise ValueError(f"{vid}/{eid}: expected {len(frames)} frame masks")
            size = None
            for i, rle in enumerate(masks):
                shape = rle.get("size") if isinstance(rle, dict) else None
                if not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
                    raise ValueError(f"{vid}/{eid}: invalid mask dimensions at frame {i}")
                if size is not None and shape != size:
                    raise ValueError(f"{vid}/{eid}: frame {i} differs in size from earlier frames")
                if not isinstance(rle.get("counts"), str) or not rle["counts"]:
                    raise ValueError(f"{vid}/{eid}: missing compressed COCO RLE counts at frame {i}")
                size = shape
            for anno_id in expression["anno_id"]:
                aid = str(anno_id)
                used_annotations.add(aid)
                gt = ground_truth.get(aid)
                if gt is None or len(gt) != len(frames) or any(mask and mask["size"] != size for mask in gt):
                    raise ValueError(f"{vid}/{eid}: ground truth {aid} has missing frames or inconsistent dimensions")
            keys.append((vid, eid))
    if used_annotations != ground_truth.keys():
        raise ValueError("Ground-truth annotation IDs differ from the IDs assigned by the full-split evaluator")
    return sorted(keys)


def score_expression(key):
    # The forked workers inherit Sa2VA's three read-only input dictionaries.
    from tools.eval import eval_davis

    video, expression = key
    jobs = queue.Queue()
    jobs.put(key)
    scored = {}
    eval_davis.eval_queue(jobs, 0, scored)
    j, f = scored[f"{video}_{expression}"]
    return video, expression, len(eval_davis.exp_dict[video]["frames"]), j, f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sa2va", type=Path, default=Path(__file__).resolve().parents[1] / "third_party/Sa2VA",
                        help="Pinned Sa2VA source checkout (default: this repo's third_party/Sa2VA)")
    parser.add_argument("--predictions", type=Path, required=True, help="Sa2VA results.json, keyed by video/expression")
    parser.add_argument("--metadata", type=Path, required=True, help="Complete validation meta_expressions.json")
    parser.add_argument("--ground-truth", type=Path, required=True, help="Matching validation mask_dict.pkl")
    parser.add_argument("--archived-metrics", type=Path, help="Optional JSON with archived J, F and J&F percentages")
    parser.add_argument("--output-dir", type=Path, required=True, help="Write rescore.json and per_expression.csv here")
    parser.add_argument("--workers", type=int, default=4, help="Number of Linux fork workers (default: 4)")
    args = parser.parse_args()
    if args.workers < 1 or "fork" not in mp.get_all_start_methods():
        parser.error("Use a positive --workers count on an OS with multiprocessing fork")
    eval_path = args.sa2va / "tools/eval/eval_davis.py"
    if not eval_path.is_file():
        parser.error(f"Missing {eval_path}. Initialize third_party/Sa2VA or pass --sa2va.")
    sys.path.insert(0, str(args.sa2va.resolve()))
    import cv2
    import numpy as np
    from tools.eval import eval_davis

    cv2.setNumThreads(1)
    eval_davis.exp_dict = eval_davis.get_meta_exp(args.metadata)
    eval_davis.mask_pred_dict = json.loads(args.predictions.read_bytes())
    with args.ground_truth.open("rb") as f:
        eval_davis.mask_dict = RLEUnpickler(f).load()
    keys = validate_inputs(eval_davis.exp_dict, eval_davis.mask_pred_dict, eval_davis.mask_dict)
    with mp.get_context("fork").Pool(min(args.workers, len(keys))) as pool:
        rows = list(pool.imap(score_expression, keys))
    scores = np.array([(row[3], row[4]) for row in rows])
    if not np.isfinite(scores).all():
        raise ValueError("The evaluator returned a non-finite per-expression score")
    j, f = scores.mean(axis=0) * 100
    metrics = {"J": float(j), "F": float(f), "J&F": float((j + f) / 2)}
    rounded = {key: round(value, 2) for key, value in metrics.items()}
    report = {
        "dataset": "Ref-DAVIS17 validation",
        "video_count": len(eval_davis.exp_dict), "expression_count": len(rows),
        "frame_expression_pairs": sum(row[2] for row in rows),
        "metrics_percent": metrics, "rounded_to_2dp": rounded,
    }
    sources = {"predictions": args.predictions, "metadata": args.metadata, "ground_truth": args.ground_truth,
               "eval_davis.py": eval_path, "metircs.py": args.sa2va / "third_parts/revos/utils/metircs.py"}
    if args.archived_metrics:
        archive = json.loads(args.archived_metrics.read_bytes())
        reference = {k: float(archive[k]) for k in metrics}
        if not all(np.isfinite(x) and 0 <= x <= 100 for x in reference.values()):
            raise ValueError("Archived J, F and J&F must be finite percentages between 0 and 100")
        report["archive_percent"] = reference
        report["rounded_delta"] = {k: round(rounded[k] - reference[k], 2) for k in metrics}
        sources["archive_metrics"] = args.archived_metrics

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as staging:
        csv_path = Path(staging) / "per_expression.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["video_id", "expression_id", "frames", "J_fraction", "F_fraction"])
            writer.writerows(rows)
        sources["per_expression.csv"] = csv_path
        report["sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
        result_path = Path(staging) / "rescore.json"
        result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        csv_path.replace(args.output_dir / csv_path.name)
        result_path.replace(args.output_dir / result_path.name)
    print(f"{len(rows)} expressions: {rounded}")


if __name__ == "__main__":
    main()
