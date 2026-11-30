# Reproducing the example and interpreting benchmark results

## Reproduce the selector example

The [quickstart](../README.md) runs the frozen CLIP encoder on 12 included frames and writes a manifest and a selection trace for two expressions. It was checked on Linux with Python 3.12.9, PyTorch 2.10.0 (CUDA 12.8 build running on CPU), Transformers 4.57.6, NumPy 2.4.4 and Pillow 12.2.0. To use these direct dependency versions, run the following in the active selector environment at the repository root.

```bash
python -m pip install -c examples/moving_shapes/constraints.txt -e .
python -m unittest discover -s tests -v
```

Use the quickstart's pinned CLIP revision, `paper` profile, five-frame budget and CPU device. Compare the two expression lists against the README and inspect `outputs/shapes-debug.json` for the frame order and greedy choices. The single-query example should give the same positions as expression `"0"` in the two-query example.

The Sa2VA and UniPixel patches apply to the documented backbone commits. Input resolution and mask ordering were checked with small fixtures. Full-checkpoint inference, baseline comparisons and new segmentation scores are pending. Four additional backbone checkouts are available as upstream source references. [Adapter instructions](../integrations/README.md) · [Pinned backbones](backbones.md)

## Archived Sa2VA-4B selections

The table identifies the manifests used by six archived Sa2VA-4B prediction files. For all 12,275 expressions, the video ID, expression ID and five recorded frame positions matched the corresponding manifest. Every position was in bounds for the prediction's ordered frame list. The SHA-256 digests identify the original manifest file bytes for anyone comparing an existing copy. The benchmark manifests, predictions and datasets are separate from the GitHub example.

| Split | Expressions | Archived J&F | Manuscript J&F | Manifest SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Ref-DAVIS17 val | 244 | 77.17 | 77.2 | `ff0fe5a06427de1fc71a1c7f04c2547f4f4c543244137858e5b7acc208434fe0` |
| MeViS valᵘ | 907 | 55.44 | 55.4 | `3df6e2b9f68522ca8e4091eeb793ff8292496354d2d7f4510fcbae2f5be94036` |
| MeViS val | 2,523 | Score unavailable for this archive | 45.4 | `ec60c185fcb25090f7d85bab91b09e0ca0615c260b03de3e9b1308cdaa6047d3` |
| Ref-YouTube-VOS val | 834 | **70.49** | **72.0** | `329b90c74852502a23c05e482698bd505ec69075fb21879ddb26b5bddb7bbcc0` |
| ReVOS overall | 5,822 | 60.09 | 60.1 | `3ed2efd1d6c9352fe6418367e807bb7bdcca80c3fc6cb20365308f2bc0c87d05` |
| Ref-SAV overall | 1,945 | 66.72 | 66.7 | `0bf13c2e7234658cd999fc7e8cbef8c898f54e7f1fc751dbb2358e319f743308` |

J measures region overlap, F measures contour accuracy, and J&F is their mean on the 0–100 reporting scale. The archived values come from saved metric summaries. Ref-DAVIS17 agrees with the manuscript after rounding. For Ref-YouTube-VOS, the run or scoring record behind 72.0 remains unresolved. The four-split mean of 62.5 is manuscript-reported.

The historical generator revision that produced these manifests is also unresolved. To compare a new run, record the selector profile, CLIP revision, frame order, manifest checksum, backbone revision, checkpoint, frame budget, propagation settings, split and evaluator. For Sa2VA-4B, distinguish its native first-five sampler from a five-frame uniform sampler. For UniPixel, the manuscript compares the native 16-frame budget with five CITE positions. [Selector profile definitions](method.md)
