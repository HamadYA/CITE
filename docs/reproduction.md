# Reproducing the example and interpreting benchmark results

## Reproduce the selector example

The [quickstart](../README.md) runs the frozen CLIP encoder on 12 included frames and writes a manifest and a selection trace for two expressions. It was checked on Linux with Python 3.12.9, PyTorch 2.10.0 (CUDA 12.8 build running on CPU), Transformers 4.57.6, NumPy 2.4.4 and Pillow 12.2.0. To use these direct dependency versions, run the following in the active selector environment at the repository root.

```bash
python -m pip install -c examples/moving_shapes/constraints.txt -e .
python -m unittest discover -s tests -v
```

Use the quickstart's pinned CLIP revision, `paper` profile, five-frame budget and CPU device. Compare the two expression lists against the README and inspect `outputs/shapes/selection_trace.json` for the frame order and greedy choices. The single-query example should give the same positions as expression `"0"` in the two-query example.

The Sa2VA and UniPixel patches apply to the documented backbone commits. The experiments below cover selector regeneration, Sa2VA-4B inference and mask scoring on Ref-DAVIS17 validation. UniPixel input resolution and mask ordering were checked with small fixtures. [Adapter instructions](../integrations/README.md) · [Pinned backbones](backbones.md)

## Run the full Ref-DAVIS17 benchmark

This run evaluates Sa2VA-4B with five CITE `archive` frames per expression. It uses all 30 validation videos, 244 expressions and 1,999 source frames. Each expression gets a mask for every frame of its video, for a total of 15,936 predictions.

| Ref-DAVIS17 validation | J | F | J&F |
| --- | ---: | ---: | ---: |
| Fresh inference | 72.9436 | 81.5016 | **77.2226** |
| Archived predictions, rescored | 72.8777 | 81.4566 | **77.1671** |
| Fresh minus archived, points | +0.0659 | +0.0450 | **+0.0555** |

The fresh run reproduces the paper's **77.2 J&F** at its reported precision. We scored the new masks directly from PNGs and independently as COCO RLE with Sa2VA's pinned evaluator. Both scoring paths agreed for all 244 expressions. Comparing new masks to archived masks gave **0.98775 mean frame IoU**. Exactly 328 of 15,936 mask pairs were pixel-identical, including 275 pairs where both masks were empty. The CSV gives each expression's J, F and J&F on a 0–100 scale and mask IoU on a 0–1 scale. [Per-expression results](results/sa2va-4b-ref-davis17.csv)

Every expression returned one segmentation output. On a single RTX A6000, loading the checkpoint took 6.6 s and the full inference run took 48 min 9 s after loading. A separate invocation of the public command in step 3 reproduced all 69 PNGs for `bike-packing/0` byte for byte.

The four-thread CPU selector took 12 min 17 s. Its 244 ordered frame lists matched the archive exactly (1,220 of 1,220 positions). The generated JSON has SHA-256 `90c5e436cec597a52364c5605910d533324c1df72d6914fd2865cd7faf7bc7b8`. It differs from the archived file by one trailing newline.

1. Install the selector from the repository root and prepare the patched Sa2VA worktree and environment in the adapter guide. Set `DAVIS` to the processed Ref-DAVIS17 directory containing `valid/JPEGImages/<video-id>/`, `valid/mask_dict.pkl` and `meta_expressions/valid/meta_expressions.json`. The public processed metadata and ground-truth mask dictionary linked below match the files used for scoring. [Selector installation](../README.md#1-install-the-selector) · [Sa2VA environment and patch](../integrations/README.md#sa2va-on-one-video-and-expression) · [Ref-DAVIS17 data](https://huggingface.co/datasets/PolyU-ChenLab/UniPixel-SFT-1M/tree/c19dfeea5a391cfd43b02191b9f0f4539f4fbd92/ref_davis17)

2. Generate the manifest from the images and queries. Run from the CITE root in a shell with `DAVIS` and `SA2VA_TREE` set to absolute paths. Use a new output directory for each run.

   ```bash
   export CITE_ROOT="$PWD"
   RUN="$CITE_ROOT/outputs/davis-full"
   META="$DAVIS/meta_expressions/valid/meta_expressions.json"
   FRAMES="$DAVIS/valid/JPEGImages"
   OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$CITE_ROOT/.venv/bin/cite-select" \
     --frames "$FRAMES" --metadata "$META" --profile archive --k 5 \
     --model openai/clip-vit-large-patch14 --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
     --device cpu --batch-size 32 --output "$RUN/selected_frames.json"
   ```

   To inspect the actual JPEGs, run `"$CITE_ROOT/.venv/bin/cite-export-frames" --frames "$FRAMES" --metadata "$META" --manifest "$RUN/selected_frames.json"`. This writes them under `$RUN/keyframes/<video-id>/<expression-id>/`.

3. Predict every expression with one checkpoint load. The runner keeps each video's RGB frames in memory across its queries and writes PNGs to `masks/<video-id>/<expression-id>/`. It uses seed 42, bfloat16 and the upstream referring-expression prompt.

   ```bash
   OMP_NUM_THREADS=2 PYTHONPATH="$SA2VA_TREE" "$SA2VA_TREE/.venv/bin/python" \
     "$CITE_ROOT/integrations/sa2va_clip.py" --all-expressions \
     --checkpoint ByteDance/Sa2VA-4B --revision 3fee777d49ee9276eac51ea3e5f9b69e81d09be6 \
     --frames-root "$FRAMES" --metadata "$META" --manifest "$RUN/selected_frames.json" \
     --output "$RUN/masks"
   ```

4. Score the PNGs against ground truth with the pinned Sa2VA evaluator. The report averages frames within each expression and then averages the 244 expressions equally. If you have the historical prediction archive, add `--predictions "$PRED/results.json"` to compute both scores and direct mask agreement.

   ```bash
   "$CITE_ROOT/.venv/bin/python" -m pip install pycocotools opencv-python-headless scikit-image
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$CITE_ROOT/.venv/bin/python" \
     "$CITE_ROOT/experiments/compare_davis_masks.py" \
     --metadata "$META" --ground-truth "$DAVIS/valid/mask_dict.pkl" \
     --manifest "$RUN/selected_frames.json" --png-root "$RUN/masks" \
     --output "$RUN/metrics.json"
   ```

## Rescore the saved Sa2VA masks

The quickest check of a manuscript score uses Sa2VA-4B's saved Ref-DAVIS17 validation predictions. Recomputing the metrics against ground truth over all 30 videos, 244 expressions and 15,936 frame–expression pairs took 18 seconds of scoring time with four CPU workers. The results were **J 72.8777, F 81.4566 and J&F 77.1671**. All three match the archived metric summary at two decimal places, and J&F rounds to the manuscript's **77.2**.

To repeat the check on Linux, initialize `third_party/Sa2VA`, set `DAVIS` to the processed dataset directory and `PRED` to the directory containing the historical prediction and metric JSONs. The scorer uses NumPy, pycocotools, OpenCV and scikit-image. The prediction file used here has SHA-256 `758504298a26159cced793395064abf5b821b20989830e503b25d73ef93668ff`. The wrapper calls the pinned evaluator's per-expression routine and writes a score report and a CSV in a separate output directory. [Scoring wrapper](../experiments/rescore_davis.py) · [Ground-truth metadata and masks](https://huggingface.co/datasets/PolyU-ChenLab/UniPixel-SFT-1M/tree/c19dfeea5a391cfd43b02191b9f0f4539f4fbd92/ref_davis17)

```bash
git submodule update --init third_party/Sa2VA
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/rescore_davis.py \
  --predictions "$PRED/results.json" --archived-metrics "$PRED/davis17_val.json" \
  --metadata "$DAVIS/meta_expressions/valid/meta_expressions.json" \
  --ground-truth "$DAVIS/valid/mask_dict.pkl" \
  --workers 4 --output-dir outputs/davis-rescore
```

## Regenerate selections on four Ref-DAVIS17 videos

We compared against the manifest used by the saved Sa2VA-4B predictions. Before comparing any outputs, we ranked the 30 validation video IDs by SHA-256 of `CITE-DAVIS-pilot-v1/<video-id>` and took the first four. They were `lab-coat`, `parkour`, `gold-fish` and `india`, totaling 306 frames and 56 expressions. Each method received the same frame ordering and a budget of five. Global-CLIP ranks frames by similarity to the complete expression. CITE's two profiles use the same CLIP features and factor prompts.

| Method | Exact five-frame lists | Archived positions recovered |
| --- | ---: | ---: |
| First five frames | 0 / 56 | 44 / 280 (15.7%) |
| Uniform five frames | 0 / 56 | 28 / 280 (10.0%) |
| Global-CLIP | 0 / 56 | 98 / 280 (35.0%) |
| CITE `paper` | 7 / 56 | 211 / 280 (75.4%) |
| CITE `archive` | **56 / 56** | **280 / 280 (100%)** |

An exact match requires the same five positions for one expression. Position recovery counts the intersection of the two sets for each expression. These metrics compare frame choices. Measuring the mask quality of a different selection requires a new backbone forward pass.

With cached CLIP weights on a six-thread Intel Core i9-13900KF CPU run, the five-method comparison took **92.3 s**. Preparing all four videos took 88.2 s. After feature preparation, scoring the full expressions for Global-CLIP took 0.84 s, and running both CITE profiles with shared prompt embeddings took 0.92 s. The first-five and uniform controls can be computed from frame counts alone. On all 244 expressions they recovered 94 and 110 of 1,220 archived positions respectively, with zero exact lists for either.

Set `DAVIS` to the processed dataset directory. From the repository root, use `REFERENCE=keyframes/ref-davis17-val/selected_frames.json`. The comparison writes the individual selections, per-video counts, input hashes and timings to JSON. The full-split run above extends the `archive` comparison to all 30 videos. The `paper` and Global-CLIP rows cover the four pilot videos. [Comparison script](../experiments/compare_selections.py)

```bash
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2 \
  python experiments/compare_selections.py \
  --frames "$DAVIS/valid/JPEGImages" \
  --metadata "$DAVIS/meta_expressions/valid/meta_expressions.json" \
  --reference "$REFERENCE" --num-videos 4 --device cpu \
  --output outputs/davis-selections.json
```

## Regenerate masks with Sa2VA-4B

We chose expression ID `0` in each of the four pilot videos before inference and used the five positions regenerated by the `archive` profile. The patched Sa2VA-4B model generated all 306 masks at 854 × 480. Each row gives J&F against the same Ref-DAVIS17 ground truth.

| Video | Frames | New J&F | Archived J&F |
| --- | ---: | ---: | ---: |
| lab-coat | 47 | 7.01 | 6.80 |
| parkour | 100 | 93.92 | 93.95 |
| gold-fish | 78 | 91.73 | 91.71 |
| india | 81 | 72.08 | 73.33 |
| **Mean over the four expressions** | **306 total** | **66.18** | **66.45** |

The new mean was **0.26 J&F points lower**, computed before rounding. Directly comparing new and archived masks gave **0.9911 mean frame IoU**, counting two empty masks as a match. Only 2 of 306 frames matched pixel for pixel. The largest J&F difference was on `india` (−1.25 points). The full-split 77.17 above comes from rescoring all 244 archived expressions.

The run used checkpoint revision `3fee777d49ee9276eac51ea3e5f9b69e81d09be6`, Sa2VA source `06912e2a6a1058a46425082338f630be8b5530e5`, the repository's adapter, seed 42, bfloat16, PyTorch 2.6.0+cu124, Transformers 4.49.0 and FlashAttention 2.7.4.post1. On one RTX A6000, loading the checkpoint took 22.3 s, followed by 57.3 s for the four expressions with the model loaded once.

To repeat, take each expression's `archive` list from the selection comparison JSON and save it in the [manifest format](method.md#frame-and-expression-identifiers). Use the [Sa2VA runner](../integrations/README.md#sa2va-on-one-video-and-expression) for each query, saving full-video PNGs under `$MASKS/<video-id>/0/`. Set `MANIFEST` to the four-expression manifest, then compare the PNGs with the archived predictions and ground truth. [Comparison script](../experiments/compare_davis_masks.py)

```bash
python experiments/compare_davis_masks.py \
  --manifest "$MANIFEST" --png-root "$MASKS" --predictions "$PRED/results.json" \
  --metadata "$DAVIS/meta_expressions/valid/meta_expressions.json" \
  --ground-truth "$DAVIS/valid/mask_dict.pkl" \
  --output outputs/davis-end-to-end.json
```

## Archived Sa2VA-4B selections

The table identifies the manifests used by six archived Sa2VA-4B prediction files. For all 12,275 expressions, the video ID, expression ID and five recorded frame positions matched the corresponding manifest. Every position was in bounds for the prediction's ordered frame list. The SHA-256 digests identify the original manifest file bytes for anyone comparing an existing copy. All six manifests are included. Their guide lists the matching source frames and expression metadata and shows how to export the images for each split. [Benchmark keyframes](../keyframes/README.md)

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
