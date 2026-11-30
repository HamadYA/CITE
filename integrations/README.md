# Using CITE selections with a segmentation backbone

Start from the [selector quickstart](../README.md) and a manifest made from the same frame list and expression IDs as your backbone inputs. Each entry, for example `manifest["shapes"]["selected_frames"]["0"]`, holds zero-based integer positions in chronological order. Both adapters give the language model the selected frames and use the full frame sequence for segmentation.

## Sa2VA on one video and expression

From the CITE root, check the quickstart's manifest against the frames and metadata. This uses only Python's standard library and prints the actual filenames at the selected positions. The following steps assume the quickstart created `.venv` in the CITE root.

```bash
export CITE_ROOT="$PWD"
"$CITE_ROOT/.venv/bin/python" integrations/sa2va_clip.py --check-inputs \
  --frames-root examples/moving_shapes/frames \
  --metadata examples/moving_shapes/metadata.json \
  --manifest outputs/shapes/selected_frames.json --video-id shapes --expression-id 0
```

For GPU inference, use Linux and a CUDA device with bfloat16 support. Sa2VA's locked legacy environment uses Python 3.11, CUDA 12.4 PyTorch wheels and Transformers 4.49.0. Create the working copy and apply the patch once. Install `uv` in the selector environment and use it to create Sa2VA's own environment under the working copy. [Sa2VA environment specification](https://github.com/bytedance/Sa2VA/blob/06912e2a6a1058a46425082338f630be8b5530e5/pyproject.toml)

```bash
git submodule update --init third_party/Sa2VA
export SA2VA_TREE="$CITE_ROOT/outputs/Sa2VA-cite"
mkdir -p "$CITE_ROOT/outputs"
git -C third_party/Sa2VA worktree add --detach "$SA2VA_TREE" 06912e2a6a1058a46425082338f630be8b5530e5
git -C "$SA2VA_TREE" apply "$CITE_ROOT/integrations/sa2va-selected-frames.patch"
cd "$SA2VA_TREE"
"$CITE_ROOT/.venv/bin/python" -m pip install uv
"$CITE_ROOT/.venv/bin/uv" sync --locked --python 3.11 --extra legacy
PYTHONPATH="$SA2VA_TREE" "$SA2VA_TREE/.venv/bin/python" "$CITE_ROOT/integrations/sa2va_clip.py" \
  --checkpoint ByteDance/Sa2VA-4B \
  --revision 3fee777d49ee9276eac51ea3e5f9b69e81d09be6 \
  --frames-root "$CITE_ROOT/examples/moving_shapes/frames" \
  --metadata "$CITE_ROOT/examples/moving_shapes/metadata.json" \
  --manifest "$CITE_ROOT/outputs/shapes/selected_frames.json" --video-id shapes --expression-id 0 \
  --output "$CITE_ROOT/outputs/shapes-sa2va/0"
```

The runner loads the patched InternVL-based model class from the working copy and downloads the specified tokenizer and weights. Its `predict_forward` accepts one to five reasoning frames through `selected_frame_indices` and uses the usual referring-expression prompt. SAM2 is conditioned at each selected position and propagates forward from the earliest one. If that position is after zero, it also propagates backward. The output contains one PNG per source frame for this expression. For another clip, supply the metadata used by the selector, the matching video and expression keys, and a separate output directory for each expression. [Sa2VA-4B checkpoint](https://huggingface.co/ByteDance/Sa2VA-4B/tree/3fee777d49ee9276eac51ea3e5f9b69e81d09be6)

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

Install the upstream inference dependencies in a separate Conda environment. This recipe uses the upstream CUDA 12.8 setup, Python 3.12 and PyTorch 2.7.1. It assumes `conda` is on the shell path and that the CUDA toolchain is available if FlashAttention builds from source. [UniPixel environment setup](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/docs/TRAIN.md)

```bash
cd "$UNIPIXEL_TREE"
conda create -y -n cite-unipixel python=3.12 pip
conda run -n cite-unipixel python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
conda run -n cite-unipixel python -m pip install packaging wheel ninja
conda run -n cite-unipixel python -m pip install flash_attn==2.8.2 --no-build-isolation
conda run -n cite-unipixel python -m pip install -r requirements.txt
```

For the example, obtain the released UniPixel-3B checkpoint and the processed MeViS validation split. The checkpoint has full weight shards, which the pinned loader reads directly. If these files are already available, place or link them at the destinations below. The validation archive is about 2 GB and contains a top-level `valid/` directory. [UniPixel checkpoint files](https://huggingface.co/PolyU-ChenLab/UniPixel-3B/tree/1de01862e7a30119ec236c2520f6ff6f7575664c) · [MeViS split archives](https://huggingface.co/datasets/PolyU-ChenLab/UniPixel-SFT-1M/tree/c19dfeea5a391cfd43b02191b9f0f4539f4fbd92/mevis)

```bash
cd "$UNIPIXEL_TREE"
"$CITE_ROOT/.venv/bin/python" - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download(
    "PolyU-ChenLab/UniPixel-3B", revision="1de01862e7a30119ec236c2520f6ff6f7575664c",
    local_dir="model_zoo/UniPixel-3B",
)
hf_hub_download(
    "PolyU-ChenLab/UniPixel-SFT-1M", "mevis/valid.tar.gz", repo_type="dataset",
    revision="c19dfeea5a391cfd43b02191b9f0f4539f4fbd92", local_dir="downloads",
)
PY
mkdir -p data/mevis
tar -xzf downloads/mevis/valid.tar.gz -C data/mevis
```

Use the CITE environment to generate a manifest with one entry per video and expression in that split, or supply a compatible existing manifest. UniPixel reads the frame list from `meta_expressions.json` in metadata order. The adapter checks that the order agrees with CITE's lexicographic sorting.

```bash
"$CITE_ROOT/.venv/bin/cite-select" --frames "$UNIPIXEL_TREE/data/mevis/valid/JPEGImages" \
  --metadata "$UNIPIXEL_TREE/data/mevis/valid/meta_expressions.json" \
  --profile paper --k 5 --output "$CITE_ROOT/outputs/mevis-cite.json"
```

Run inference from the patched checkout using the UniPixel environment. A five-frame manifest supplies five distinct source observations. UniPixel's video processor repeats the last image in an odd-length list to make an even number of inputs. SAM2 receives the five original positions and propagates in both temporal directions as needed. The released checkpoint sets `sam2_batch_mode=false`, the required video mode. [Upstream video preprocessing](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/unipixel/dataset/utils.py#L312-L325) · [UniPixel-3B configuration](https://huggingface.co/PolyU-ChenLab/UniPixel-3B/blob/1de01862e7a30119ec236c2520f6ff6f7575664c/config.json)

```bash
cd "$UNIPIXEL_TREE"
PYTHONPATH="$UNIPIXEL_TREE" conda run --no-capture-output -n cite-unipixel python -m unipixel.eval.infer_seg \
  --dataset mevis --split valid --model_path model_zoo/UniPixel-3B \
  --sample_frames 5 --selected_frame_file "$CITE_ROOT/outputs/mevis-cite.json" \
  --device cuda --workers 0 --seg_pred_path "$CITE_ROOT/outputs/unipixel-mevis"
```

UniPixel writes `<seg_pred_path>/<video-id>/<expression-id>/<frame>.png`. UniPixel input validation and mask ordering were exercised with small fixtures, and full-checkpoint verification is pending for this adapter. Sa2VA-4B was run end to end on all 244 Ref-DAVIS17 validation expressions. Use `--all-expressions` to load the model once and save masks under `<output>/<video-id>/<expression-id>/`. [Full Sa2VA benchmark](../docs/reproduction.md#run-the-full-ref-davis17-benchmark) · [Sa2VA upstream license](https://github.com/bytedance/Sa2VA/blob/06912e2a6a1058a46425082338f630be8b5530e5/LICENSE) · [UniPixel upstream license](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/LICENSE)
