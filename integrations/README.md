# Using CITE selections with a segmentation backbone

Start from the [selector quickstart](../README.md) and a manifest made from the same frame list and expression IDs as your backbone inputs. Each entry, for example `manifest["shapes"]["selected_frames"]["0"]`, holds zero-based integer positions in chronological order. Both adapters give the language model the selected frames and use the full frame sequence for segmentation.

## Sa2VA on one video and expression

From the CITE root, check the quickstart's manifest against the frames and metadata. This uses only Python's standard library and prints the actual filenames at the selected positions.

```bash
export CITE_ROOT="$PWD"
python integrations/sa2va_clip.py --check-inputs \
  --frames-root examples/moving_shapes/frames \
  --metadata examples/moving_shapes/metadata.json \
  --manifest outputs/shapes.json --video-id shapes --expression-id 0
```

For GPU inference, create a working copy of the pinned Sa2VA checkout and apply the adapter once. The patch extends the InternVL-based model's `predict_forward` with `selected_frame_indices`. It conditions SAM2 at each selected position, propagates forward from the earliest position, and also propagates backward when that position is after frame zero. The runner loads the patched model class directly from this checkout.

```bash
git submodule update --init third_party/Sa2VA
export SA2VA_TREE="$CITE_ROOT/outputs/Sa2VA-cite"
mkdir -p "$CITE_ROOT/outputs"
git -C third_party/Sa2VA worktree add --detach "$SA2VA_TREE" 06912e2a6a1058a46425082338f630be8b5530e5
git -C "$SA2VA_TREE" apply "$CITE_ROOT/integrations/sa2va-selected-frames.patch"
cd "$SA2VA_TREE"
uv sync --extra legacy
PYTHONPATH="$SA2VA_TREE" .venv/bin/python "$CITE_ROOT/integrations/sa2va_clip.py" \
  --checkpoint ByteDance/Sa2VA-4B \
  --frames-root "$CITE_ROOT/examples/moving_shapes/frames" \
  --metadata "$CITE_ROOT/examples/moving_shapes/metadata.json" \
  --manifest "$CITE_ROOT/outputs/shapes.json" --video-id shapes --expression-id 0 \
  --output "$CITE_ROOT/outputs/shapes-sa2va/0"
```

This example uses a CUDA device with bfloat16 support and the InternVL2.5-based Sa2VA-4B checkpoint. An immutable Hub commit can be supplied via `--revision`. The output contains one PNG per source frame for this expression. The adapter accepts one to five reasoning frames and uses the checkpoint's usual referring-expression prompt. For another clip, supply the metadata used by the selector, the matching video and expression keys, and a separate output directory for each expression. [Sa2VA installation and model families](https://github.com/bytedance/Sa2VA/blob/06912e2a6a1058a46425082338f630be8b5530e5/README.md)

## UniPixel with MeViS metadata

Open a shell in the CITE root to prepare a working copy of the pinned UniPixel checkout. The patch adds `--selected_frame_file` to the upstream segmentation entry point and passes selected positions to its SAM2 model. It preserves the upstream 16-frame default for ordinary calls. Set `--sample_frames 5` explicitly for a CITE five-frame run.

```bash
export CITE_ROOT="$PWD"
git submodule update --init third_party/UniPixel
export UNIPIXEL_TREE="$CITE_ROOT/outputs/UniPixel-cite"
mkdir -p "$CITE_ROOT/outputs"
git -C third_party/UniPixel worktree add --detach "$UNIPIXEL_TREE" bb15fce5e4197484157b0bcee12cf44ea18e2deb
git -C "$UNIPIXEL_TREE" apply "$CITE_ROOT/integrations/unipixel-selected-frames.patch"
```

Place the processed MeViS validation data and model files in the working copy using upstream's layout. For the `valid` split, the inputs are `data/mevis/valid/meta_expressions.json` and `data/mevis/valid/JPEGImages/<video-id>/<frame>.jpg`. UniPixel's loader uses the metadata order, so the adapter checks that it agrees with the lexicographically sorted frame names used by CITE. Prepare the UniPixel-3B checkpoint and any base weights referenced in its configuration. Use its upstream environment for inference. [UniPixel environment setup](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/docs/TRAIN.md) · [UniPixel data and checkpoints](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/docs/EVAL.md)

In the CITE environment, generate a manifest with one entry per video and expression in that split. A compatible existing manifest can be used directly.

```bash
cite-select --frames "$UNIPIXEL_TREE/data/mevis/valid/JPEGImages" \
  --metadata "$UNIPIXEL_TREE/data/mevis/valid/meta_expressions.json" \
  --profile paper --k 5 --output "$CITE_ROOT/outputs/mevis-cite.json"
```

In the UniPixel environment, run the selected-frame inference entry point. SAM2 must operate in video mode (`sam2_batch_mode=false` in the checkpoint configuration). It receives a segmentation embedding at each selected position and propagates in both temporal directions as needed.

```bash
cd "$UNIPIXEL_TREE"
PYTHONPATH=. python -m unipixel.eval.infer_seg \
  --dataset mevis --split valid --model_path model_zoo/UniPixel-3B \
  --sample_frames 5 --selected_frame_file "$CITE_ROOT/outputs/mevis-cite.json" \
  --device cuda --workers 0 --seg_pred_path "$CITE_ROOT/outputs/unipixel-mevis"
```

UniPixel writes `<seg_pred_path>/<video-id>/<expression-id>/<frame>.png`. Both patches were checked against the source revisions above. Input validation and mask ordering were exercised with small fixtures. Full-checkpoint inference and benchmark measurements remain pending. [Sa2VA upstream license](https://github.com/bytedance/Sa2VA/blob/06912e2a6a1058a46425082338f630be8b5530e5/LICENSE) · [UniPixel upstream license](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/LICENSE)
