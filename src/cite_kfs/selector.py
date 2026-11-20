"""CITE evidence curves, standalone utility and greedy frame selection.

The paper profile applies the manuscript's constants and pooled appearance group
to the archived lexical and motion heuristics. The archive profile uses the
constants and factor grouping in the nested Sa2vaNew evaluation generator.
"""

from dataclasses import dataclass

import numpy as np

from .factors import build_prompts, parse_query


@dataclass(frozen=True)
class Profile:
    """Weights follow relevance, uniqueness, temporal gap, transition, indispensability."""

    radius: int
    window: int
    utility_weights: tuple[float, float, float, float, float]
    redundancy: float
    pool_appearance: bool
    peak_sort: str


PROFILES = {
    "paper": Profile(1, 5, (0.20, 0.20, 0.30, 0.15, 0.15), 0.40, True, "stable"),
    "archive": Profile(2, 8, (0.25, 0.20, 0.15, 0.20, 0.20), 0.20, False, "quicksort"),
}


@dataclass
class VideoFeatures:
    """Per-video unit CLIP embeddings and frame-difference measurements in frame order."""

    embeddings: np.ndarray
    magnitude: np.ndarray
    x_shift: np.ndarray
    y_shift: np.ndarray


def normalize_curve(values):
    """Min-max normalize over frames, mapping a constant evidence curve to zero."""
    values = np.asarray(values, dtype=np.float32)
    width = float(values.max()) - float(values.min())
    if width < 1e-8:
        return np.zeros_like(values)
    return (values - values.min()) / width


def _direction_curve(direction, video):
    if direction in {"towards", "towards_camera"}:
        return video.magnitude
    if direction in {"away", "away_from_camera"}:
        return normalize_curve(1.0 - video.magnitude)

    if direction in {"left", "right_to_left", "right", "left_to_right"}:
        shift = video.x_shift
    else:
        shift = video.y_shift
    if direction in {"left", "right_to_left", "up", "bottom_to_top"}:
        shift = -shift
    return normalize_curve(np.maximum(shift, 0.0) * (0.25 + video.magnitude))


def _evidence(parsed, video, encoder):
    curves = {}
    prompts, factors = build_prompts(parsed)
    if prompts:
        similarities = encoder.encode_texts(prompts) @ video.embeddings.T
        for (kind, value), row in zip(factors, similarities):
            score = normalize_curve(row)
            if kind == "action":
                score = normalize_curve(0.7 * score + 0.3 * video.magnitude)
            curves[f"{kind}:{value}"] = score
    for direction in parsed["movement_direction"]:
        curves[f"movement_direction:{direction}"] = _direction_curve(direction, video)
    return curves


def _local_novelty(embeddings):
    novelty = np.zeros(len(embeddings), dtype=np.float32)
    if len(embeddings) > 1:
        adjacent = np.einsum("ij,ij->i", embeddings[:-1], embeddings[1:])
        novelty[0] = 1.0 - adjacent[0]
        novelty[-1] = 1.0 - adjacent[-1]
        novelty[1:-1] = 1.0 - 0.5 * (adjacent[1:] + adjacent[:-1])
    return normalize_curve(novelty)


def _group_evidence(curves, profile, candidates):
    strongest = {}
    for factor, curve in curves.items():
        group = factor.split(":", 1)[0]
        if profile.pool_appearance and group in {"color", "texture", "material"}:
            group = "appearance"
        evidence = curve[candidates]
        if group in strongest:
            evidence = np.maximum(strongest[group], evidence)
        strongest[group] = evidence
    return np.stack(list(strongest.values())).astype(np.float64)


def _candidate_utilities(video, candidates, cosine, curves, ranks, parsed, profile):
    """Compute the five standalone terms for every candidate frame."""
    relevance = np.mean(list(curves.values()), axis=0)
    if parsed["actions"] or parsed["movement_direction"]:
        relevance += 0.15 * video.magnitude

    t = len(relevance)
    positions = np.asarray(candidates)
    distances = np.abs(positions[:, None] - positions)
    local_neighbors = (distances > 0) & (distances <= profile.window)
    replacement = np.where(local_neighbors, cosine * relevance[positions], 0.0)
    uniqueness = np.maximum(relevance[positions] - replacement.max(axis=1), 0.0)

    left = np.r_[0, positions[:-1]]
    right = np.r_[positions[1:], t - 1]
    gap = relevance[positions] * (right - left) / max(t - 1, 1)

    difference = np.abs(np.diff(relevance))
    gradient = np.maximum(np.r_[0.0, difference], np.r_[difference, 0.0])
    transition = 0.4 * video.magnitude + 0.4 * _local_novelty(video.embeddings)
    transition += 0.2 * np.minimum(gradient, 1.0)

    indispensable = np.zeros(t)
    for ranking in ranks.values():
        indispensable[ranking[:2]] += 1.0 / len(ranks)
    terms = {
        "relevance": relevance[positions],
        "uniqueness": uniqueness,
        "gap": gap,
        "transition": transition[positions],
        "indispensability": indispensable[positions],
    }
    utility = np.asarray(profile.utility_weights) @ np.stack(list(terms.values()))
    return utility, terms, distances


def select_frames(video, query, encoder, *, k=5, profile="paper", debug=False):
    """Return chronological zero-based positions and an optional selection trace.

    Prepare a VideoFeatures instance once, then call this function for each
    expression about the same video. The encoder must return unit text vectors
    in the same CLIP embedding space as video.embeddings.
    """
    if k < 1 or not len(video.embeddings):
        raise ValueError("Selection requires a positive budget and at least one frame.")
    if profile not in PROFILES:
        raise ValueError(f"Unknown selection profile: {profile}")
    settings = PROFILES[profile]
    parsed = parse_query(query)
    curves = _evidence(parsed, video, encoder)
    t = len(video.embeddings)
    if not curves:
        selected = np.linspace(0, t - 1, min(k, t), dtype=int).tolist()
        trace = {"query": query, "factors": parsed, "reason": "uniform_fallback"} if debug else None
        return selected, trace

    # The archive used NumPy's default quicksort for peaks. The paper leaves
    # peak ties unspecified; stable order gives the earlier frame precedence.
    ranks = {name: np.argsort(-curve, kind=settings.peak_sort) for name, curve in curves.items()}
    peaks = {name: np.sort(rank[:max(k, 2)]).tolist() for name, rank in ranks.items()}
    candidates = set()
    for indices in peaks.values():
        for idx in indices:
            candidates.update(range(max(0, idx - settings.radius), min(t, idx + settings.radius + 1)))
    positions = np.array(sorted(candidates))
    embeddings = video.embeddings[positions]
    cosine = embeddings @ embeddings.T
    utilities, terms, distances = _candidate_utilities(
        video, positions, cosine, curves, ranks, parsed, settings,
    )
    groups = _group_evidence(curves, settings, positions)
    covered = np.zeros((len(groups), 1))
    chosen = []
    steps = []

    for _ in range(min(k, len(positions))):
        gain = np.maximum(groups - covered, 0.0).mean(axis=0)
        redundancy = np.zeros(len(positions))
        if chosen:
            proximity = 1.0 / (1.0 + distances[:, chosen].min(axis=1))
            visual = cosine[:, chosen].max(axis=1)
            if profile == "archive":
                visual = np.maximum(visual, 0.0)
            redundancy = 0.6 * proximity + 0.4 * visual
        scores = utilities + 0.25 * gain - settings.redundancy * redundancy
        scores[chosen] = -np.inf
        best = int(np.argmax(scores))  # sorted candidate positions settle exact greedy ties
        chosen.append(best)
        covered = np.maximum(covered, groups[:, best:best + 1])
        if debug:
            steps.append({
                "frame": int(positions[best]), "score": float(scores[best]),
                "utility": float(utilities[best]), "coverage_gain": float(gain[best]),
                "redundancy": float(redundancy[best]),
            })

    selected = sorted(positions[chosen].tolist())
    trace = None
    if debug:
        trace = {
            "query": query, "factors": parsed, "reason": "greedy", "factor_peaks": peaks,
            "candidates": positions.tolist(),
            "utility_terms": {key: value.tolist() for key, value in terms.items()},
            "steps": steps,
        }
    return selected, trace
