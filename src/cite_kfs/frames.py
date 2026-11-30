"""Resolve input frame names in the canonical order used by CITE manifests."""

from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def directory_frames(root):
    """List supported files directly in a single-video directory, in filename order."""
    paths = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No supported frame images in {root}")
    return paths


def metadata_frames(root, video_id, record):
    """Resolve the sorted frame list named by one RVOS metadata record."""
    if not video_id or Path(video_id).is_absolute() or ".." in Path(video_id).parts:
        raise ValueError(f"Expected a relative video ID, got {video_id!r}.")
    if not isinstance(record, dict):
        raise ValueError(f"Video {video_id!r} must be an object with a frame list.")
    names = record.get("frames")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f"Video {video_id!r} must have a nonempty list of frame names.")
    paths = []
    for name in sorted(names):
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid frame name {name!r} for {video_id!r}.")
        path = root / video_id / name
        if not path.suffix:
            path = path.with_suffix(".jpg")
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            raise ValueError(f"Missing or unsupported frame image: {path}")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate source frame in {video_id!r}.")
    return paths
