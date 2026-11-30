# How CITE selects frames

For each referring expression, CITE returns the zero-based positions of up to `K` frames in the ordered input video. It uses an image–text encoder and global frame differences. It needs no masks, grounding checkpoint or training step. Different expressions about one video share the same frame embeddings and motion measurements.

## From an expression to a manifest

| Step | Computation | Implementation |
| --- | --- | --- |
| 1. Prepare the video | Decode RGB frames in filename order. Encode them in batches with frozen CLIP ViT-L/14 and normalize the projected embeddings. For each consecutive pair, measure grayscale change and the displacement of the center of that change. | [Frame encoder and motion computation](../src/cite_kfs/encoder.py) |
| 2. Extract factors | Lowercase the English expression. Match color, texture, material and action words, then look up directional and spatial phrases. Unassigned informative tokens become candidate nouns. For *a red square moving right*, the factors are *red*, *square*, *moving* and *right*. | [Full vocabularies, phrase order and prompt templates](../src/cite_kfs/factors.py) |
| 3. Score factors | Score each semantic prompt against all frame embeddings. Min–max normalize over time for that factor. Constant curves become zero. For actions, combine normalized semantic evidence and motion magnitude with weights 0.7 and 0.3, and normalize again. For a horizontal or vertical direction, use the positive part of the corresponding signed displacement weighted by motion magnitude plus 0.25. | [Factor evidence and direction curves](../src/cite_kfs/selector.py) |
| 4. Build a candidate pool | Keep the top `max(K, 2)` positions for each factor, capped by video length. Expand each peak by the profile's temporal radius, clip at the ends of the video, and take the union. | [Candidate construction in select_frames](../src/cite_kfs/selector.py) |
| 5. Choose complementary frames | Calculate standalone utility for each candidate. At each step, add the candidate with the largest utility plus marginal cue coverage minus visual and temporal redundancy. Return selected positions sorted in time. | [Scoring profiles and greedy loop](../src/cite_kfs/selector.py) |

The five utility terms capture average factor relevance, how hard a frame is to replace with a nearby candidate, the time gap it represents, local transitions, and how often it falls in a factor's top two. Coverage is the mean improvement in the best evidence seen for each active factor group. Redundancy combines proximity to the nearest selected frame (0.6) and maximum visual similarity to the selection (0.4).

If the parser finds no factors, selection falls back to evenly spaced positions, including both endpoints when the budget permits. A short clip yields at most one entry per source frame. The debug output lists each factor's peak positions, the candidate frames in chronological order, and each greedy choice with its utility, aggregate coverage gain and redundancy penalty.

## Paper and archive profiles

| Setting | `paper` (default) | `archive` |
| --- | --- | --- |
| Peak expansion radius / uniqueness window, in frames | 1 / 5 | 2 / 8 |
| Relevance, uniqueness, gap, transition, indispensability weights | 0.20, 0.20, 0.30, 0.15, 0.15 | 0.25, 0.20, 0.15, 0.20, 0.20 |
| Coverage reward / redundancy penalty | 0.25 / 0.40 | 0.25 / 0.20 |
| Appearance cues in coverage | One group for color, texture and material | A separate group for each type present |
| Equal-scoring factor peaks | Stable sort, earlier frame first | NumPy quicksort, matching the source's ordering |
| Visual term in redundancy | Maximum cosine similarity | Maximum cosine similarity floored at zero |

Both profiles default to five frames and settle exact greedy-score ties by the earlier candidate. The paper profile reconstructs the manuscript's settings using the available lexical rules and frame-difference implementation. The archive profile follows the nested Sa2vaNew file `projects/sa2va/evaluation/generate_davis_attribute_keyframes_counterfactual.py` with SHA-256 `7f8c6624e5bcca8a24944e5b7e33caf97a5fcb6a72d8bb93ccb369b81881360b`. Historical benchmark predictions identify their selected indices, but the exact generating revision is still unresolved.

## Frame and expression identifiers

The command-line interface accepts a single directory and query, or a dataset root and metadata file. In dataset mode, frame names are sorted lexicographically within each video's metadata. A name without an extension resolves to a JPEG with the same stem. For example, for metadata names `00000`, `00005`, `00010`, a selected position of `1` points to `00005.jpg`. Keep the full ordered list and the original expression ID when passing the selection to an adapter. [CLI and manifest writer](../src/cite_kfs/cli.py) · [Complete input example](../examples/moving_shapes/metadata.json)

## Use CITE in Python

Run this example from the project root after installing the selector. Pass the same `video` object to subsequent calls for additional expressions. Indexing the original `paths` list gives the selected filenames.

```python
from pathlib import Path
from cite_kfs import ClipEncoder, prepare_video, select_frames

paths = sorted(Path("examples/moving_shapes/frames/shapes").glob("*.png"))
encoder = ClipEncoder(
    "openai/clip-vit-large-patch14", device="cpu",
    revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
)
video = prepare_video(paths, encoder)
positions, trace = select_frames(
    video, "a red square moving right", encoder, k=5, profile="paper", debug=True
)
print([paths[i].name for i in positions])
```

## Limits

The parser uses a fixed English vocabulary and phrase matching. For example, in the demo it recognizes the word *moving* and the phrase *moving right* separately. It extracts *blue* and *circle* from the second expression, while *on the left* has no matching spatial template. Global frame differences respond to camera motion as well as object motion. The debug trace exposes these effects, and the full expression still goes to the downstream model.
