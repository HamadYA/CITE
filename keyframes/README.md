# Benchmark keyframes

These six manifests contain the five frame positions used for each of **12,275 referring expressions** in the archived Sa2VA-4B + CITE runs. Each list was matched to the recorded inference input by video and expression ID. All positions are in bounds for their video's ordered frame list.

| Split | Videos | Expressions | Manifest | SHA-256 of the original file |
| --- | ---: | ---: | --- | --- |
| Ref-DAVIS17 val | 30 | 244 | [JSON](ref-davis17-val/selected_frames.json) | `ff0fe5a06427de1fc71a1c7f04c2547f4f4c543244137858e5b7acc208434fe0` |
| MeViS val | 140 | 2,523 | [JSON](mevis-val/selected_frames.json) | `ec60c185fcb25090f7d85bab91b09e0ca0615c260b03de3e9b1308cdaa6047d3` |
| MeViS valᵘ | 50 | 907 | [JSON](mevis-val-u/selected_frames.json) | `3df6e2b9f68522ca8e4091eeb793ff8292496354d2d7f4510fcbae2f5be94036` |
| Ref-YouTube-VOS val | 202 | 834 | [JSON](ref-youtube-vos-val/selected_frames.json) | `329b90c74852502a23c05e482698bd505ec69075fb21879ddb26b5bddb7bbcc0` |
| ReVOS overall | 416 | 5,822 | [JSON](revos/selected_frames.json) | `3ed2efd1d6c9352fe6418367e807bb7bdcca80c3fc6cb20365308f2bc0c87d05` |
| Ref-SAV overall | 1,147 | 1,945 | [JSON](ref-sav/selected_frames.json) | `0bf13c2e7234658cd999fc7e8cbef8c898f54e7f1fc751dbb2358e319f743308` |

The files preserve the archived JSON bytes. On Ref-DAVIS17 val, the `archive` profile independently regenerated all 244 selections. The `paper` profile matched 7 of 56 expression lists in a four-video pilot. For the other five splits, verification used saved inference records. [Reproduction results](../docs/reproduction.md) · [Selector profiles](../docs/method.md)

## Export the selected images

Read a selection as `manifest[video_id]["selected_frames"][expression_id]`. Keep the IDs as strings. Each integer is a zero-based position in the video's lexicographically sorted metadata frame names. For example, `bike-packing` expression `"0"` (“a black bike”) selects positions `[47, 49, 57, 58, 59]`.

Obtain the source images and expression metadata for your split. These are the paths verified against the archived Sa2VA-4B inputs. Paths in the table are relative to the processed Sa2VA `data/video_datas` directory. The Ref-YouTube-VOS row uses the 202-video challenge subset, and both MeViS rows use v2 expressions.

| Split directory | Frame root | Expression metadata |
| --- | --- | --- |
| `ref-davis17-val` | `davis17/valid/JPEGImages` | `davis17/meta_expressions/valid/meta_expressions.json` |
| `mevis-val` | `mevis_v2/valid/JPEGImages` | `mevis_v2/valid/meta_expressions_v2_release.json` |
| `mevis-val-u` | `mevis_v2/valid_u/JPEGImages` | `mevis_v2/valid_u/meta_expressions_v2.json` |
| `ref-youtube-vos-val` | `rvos/New/valid/JPEGImages` | `rvos/New/valid/meta_expressions_challenge.json` |
| `revos` | `revos` | `revos/meta_expressions_valid_.json` |
| `ref-sav` | `ref_sav_eval/videos` | `ref_sav_eval/meta_expressions_valid.json` |

With the package installed, run this from the repository root. Set `DATA` to your processed dataset directory. For another split, change `SPLIT`, `FRAMES` and `META` together using the table above.

```bash
DATA=/path/to/data/video_datas
SPLIT=ref-davis17-val
FRAMES="$DATA/davis17/valid/JPEGImages"
META="$DATA/davis17/meta_expressions/valid/meta_expressions.json"
cite-export-frames --manifest "keyframes/$SPLIT/selected_frames.json" \
  --frames "$FRAMES" --metadata "$META"
ls "keyframes/$SPLIT/keyframes/bike-packing/0"  # Ref-DAVIS17 example
```

The selected images appear beside each split's manifest under `keyframes/<video-id>/<expression-id>/`. ReVOS preserves nested video IDs such as `LV-VIS/test/00008`. Across the six splits, an export creates 61,375 image files. The same source frame can appear under multiple expressions. Git tracks the six position manifests and the worked example. Benchmark images are generated locally from your dataset copy. [Exporter usage](../README.md#export-the-selected-images)

## Regenerate a selection from the source video and text

To compute new positions, use the same variables and a separate run directory. The following reproduces the `archive` profile with five frames and the pinned CLIP encoder. For Ref-DAVIS17 the two manifests contain identical selections for every expression. The final check prints whether your generated lists match the released lists on the chosen split.

```bash
RUN="outputs/$SPLIT"
cite-select --frames "$FRAMES" --metadata "$META" \
  --profile archive --k 5 --device cpu \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  --output "$RUN/selected_frames.json"
cite-export-frames --manifest "$RUN/selected_frames.json" --frames "$FRAMES" --metadata "$META"
python - "$RUN/selected_frames.json" "keyframes/$SPLIT/selected_frames.json" <<'PY'
import json
import sys
from pathlib import Path

fresh, archived = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
print("Selections match:", fresh == archived)
PY
```
