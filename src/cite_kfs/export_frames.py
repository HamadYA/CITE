"""Copy the original images named by a CITE selection manifest."""

import argparse
import json
import shutil
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from .frames import directory_frames, metadata_frames


def _read_mapping(path):
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Expected a nonempty JSON object in {path}")
    return data


def _check_id(value, *, allow_subdirs=False):
    # Dataset video IDs can include slash-separated categories, e.g. OVIS/train/clip.
    parts = value.split("/")
    if (any(part in {"", ".", ".."} for part in parts)
            or any(PureWindowsPath(part).drive for part in parts)
            or "\\" in value or "\x00" in value or (len(parts) > 1 and not allow_subdirs)):
        raise ValueError(f"Unsafe path in manifest ID: {value!r}")


def export_files(manifest, frames, metadata, video_id):
    """Map output paths to source images, validating the entire request before copying."""
    selected = _read_mapping(manifest)
    if video_id is not None:
        if video_id not in selected:
            raise ValueError(f"Video ID {video_id!r} is missing from the manifest.")
        selected = {video_id: selected[video_id]}
    videos = None
    if metadata is not None:
        videos = _read_mapping(metadata).get("videos")
        if not isinstance(videos, dict):
            raise ValueError(f"Expected a 'videos' object in {metadata}")
    elif len(selected) != 1:
        raise ValueError("For multiple videos, pass their --metadata or select one flat directory with --video-id.")

    root = frames.resolve(strict=True)
    files = {}
    for vid, entry in selected.items():
        _check_id(vid, allow_subdirs=True)
        queries = entry.get("selected_frames") if isinstance(entry, dict) else None
        if not isinstance(queries, dict) or not queries:
            raise ValueError(f"Expected a nonempty 'selected_frames' object for {vid!r}.")
        if videos is None:
            paths = directory_frames(root)
        else:
            if vid not in videos:
                raise ValueError(f"Video {vid!r} is missing from the metadata.")
            record = videos[vid]
            paths = metadata_frames(root, vid, record)
            if "expressions" in record and (
                not isinstance(record["expressions"], dict) or not queries.keys() <= record["expressions"].keys()
            ):
                raise ValueError(f"Manifest expression IDs for {vid!r} are missing from the metadata.")
        for eid, indices in queries.items():
            _check_id(eid)
            if (not isinstance(indices, list) or not indices
                    or any(type(i) is not int or not 0 <= i < len(paths) for i in indices)
                    or indices != sorted(set(indices))):
                raise ValueError(f"Expected distinct, ordered, in-range positions for {vid!r}/{eid!r}.")
            for i in indices:
                src = paths[i]
                if not src.resolve(strict=True).is_relative_to(root):
                    raise ValueError(f"Source frame resolves outside --frames: {src}")
                dst = Path(vid) / eid / src.name
                if dst in files:
                    raise ValueError(f"Two selections resolve to the same export path: {dst}")
                files[dst] = src
    return files


def _same_bytes(left, right):
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as a, right.open("rb") as b:
        while chunk := a.read(1024 * 1024):
            if b.read(len(chunk)) != chunk:
                return False
        return not b.read(1)


def _verify_export(output, files):
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f"Expected an export directory at {output}. Choose a new --output.")
    expected_dirs = {p for relative in files for p in relative.parents}
    present = set()
    for path in output.rglob("*"):
        relative = path.relative_to(output)
        if path.is_symlink():
            raise ValueError(f"Existing export contains a symlink at {relative}. Choose a new --output.")
        if path.is_dir() and relative in expected_dirs:
            continue
        if relative not in files or not path.is_file():
            raise ValueError(f"Existing export has an unexpected entry at {relative}. Choose a new --output.")
        if not _same_bytes(files[relative], path):
            raise ValueError(f"Existing export differs at {relative}. Choose a new --output.")
        present.add(relative)
    missing = files.keys() - present
    if missing:
        raise ValueError(f"Existing export is missing {min(missing)}. Choose a new --output.")


def publish(output, files):
    """Atomically publish a new tree, or verify a completed export on a retry."""
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError(f"Expected a directory destination at {output}. Choose a new --output.")
    if output.is_dir() and any(output.iterdir()):
        _verify_export(output, files)
        return "Verified"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cite-export-", dir=output.parent) as scratch:
        staged = Path(scratch) / "keyframes"
        for relative, source in files.items():
            destination = staged / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        try:
            if output.is_dir() and not output.is_symlink():
                # Removing an empty placeholder allows the rename on Windows as well as POSIX.
                output.rmdir()
            staged.rename(output)
        except OSError:
            # Another exporter may have published the destination during the copy.
            if not output.exists():
                raise
            _verify_export(output, files)
            return "Verified"
    return "Exported"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cite-export-frames", description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Existing CITE selected_frames.json")
    parser.add_argument("--frames", type=Path, required=True, help="Single frame folder or parent of video folders")
    parser.add_argument("--metadata", type=Path, help="RVOS metadata for a dataset frame root")
    parser.add_argument("--video-id", help="Export a single manifest video")
    parser.add_argument("--output", type=Path, help="Destination tree (default: keyframes/ beside the manifest)")
    args = parser.parse_args(argv)
    output = args.output if args.output is not None else args.manifest.parent / "keyframes"
    try:
        files = export_files(args.manifest, args.frames, args.metadata, args.video_id)
        action = publish(output, files)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"{action} {len(files)} selected images in {output}")


if __name__ == "__main__":
    main()
