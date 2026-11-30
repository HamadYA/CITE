# CITE

**Complementary and Irreplaceable Temporal Evidence for Keyframe Selection**

Official repository for the WACV 2027 paper. [Conference listing](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers)

CITE chooses video frames for a referring expression such as *a red square moving right*. The selector uses frozen CLIP features and frame differences, then writes the chosen positions to `selected_frames.json`. The exporter copies the corresponding images into a `keyframes/` directory beside that file. A segmentation backbone can use the selected positions for reasoning and produce masks for the full video.

| What you want | Where to start |
| --- | --- |
| Open a worked example | [Red square images](examples/moving_shapes/keyframes/shapes/0) · [Blue circle images](examples/moving_shapes/keyframes/shapes/1) · [Frame positions](examples/moving_shapes/selected_frames.json) |
| Generate keyframes for a new expression | [Single-video guide](#3-select-frames-for-your-own-expression) |
| Get the exact keyframes used in the benchmarks | [Six split manifests and export instructions](keyframes/README.md) |
| Reproduce the 77.2 J&F result with Sa2VA-4B | [Full Ref-DAVIS17 guide](docs/reproduction.md#run-the-full-ref-davis17-benchmark) |

## 1. Install the selector

The selector requires Python 3.10+. If you already have a checkout, start with the virtual environment commands in its root.

```bash
git clone https://github.com/HamadYA/CITE.git
cd CITE
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cite-select --help
cite-export-frames --help
```

The first selection loads `openai/clip-vit-large-patch14` from Hugging Face. For offline use, pass `--model /path/to/local/clip-snapshot` pointing to the model weights, processor and tokenizer. The selector runs on CPU or CUDA independently of the six downstream repositories.

## 2. Select frames for the included video

The example contains 12 numbered frames. A blue circle appears early in the clip and a red square moves right later. Run both expressions together to reuse the image embeddings and motion measurements.

```bash
RUN=outputs/shapes
cite-select \
  --frames examples/moving_shapes/frames \
  --metadata examples/moving_shapes/metadata.json \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  --profile paper --k 5 --device cpu \
  --output "$RUN/selected_frames.json" \
  --debug "$RUN/selection_trace.json"
cat "$RUN/selected_frames.json"
```

On CPU, the example produced this manifest with PyTorch 2.10.0 and Transformers 4.57.6. The red-square query selects later frames, and the blue-circle query includes the beginning of the clip.

```json
{
  "shapes": {
    "selected_frames": {
      "0": [5, 6, 7, 8, 9],
      "1": [0, 1, 2, 4, 7]
    }
  }
}
```

Position `0` is the first frame. The debug file records the filenames, parsed cues, candidate frames and greedy choices.

### Export the selected images

From the repository root, run the exporter with the same frames and metadata. You can also use an existing manifest and skip loading CLIP.

```bash
cite-export-frames \
  --manifest outputs/shapes/selected_frames.json \
  --frames examples/moving_shapes/frames \
  --metadata examples/moving_shapes/metadata.json
ls outputs/shapes/keyframes/shapes/0
```

The output folder now contains the JSON and both sets of images. Each expression has its own folder because different expressions can select different frames from the same video.

```text
outputs/shapes/
├── selected_frames.json
├── selection_trace.json
└── keyframes/shapes/
    ├── 0/    00005.png  00006.png  00007.png  00008.png  00009.png
    └── 1/    00000.png  00001.png  00002.png  00004.png  00007.png
```

The exporter preserves original filenames and bytes. To use a different destination, pass `--output DIR`. Repeating an export to an existing folder verifies its contents. Use a fresh destination when changing the selection. For a benchmark, use its saved manifest and the matching dataset frame root and metadata. [Benchmark guide](keyframes/README.md)

## 3. Select frames for your own expression

Put the decoded frames for one clip in a directory, with zero-padded names in temporal order. For an MP4, you can extract one PNG per decoded frame with FFmpeg. Use an empty folder for each clip.

```bash
mkdir -p data/my-clip
ffmpeg -i input.mp4 -map 0:v:0 -vsync 0 -start_number 0 data/my-clip/%08d.png
```

The following commands work with the included clip. To use your own, change `FRAMES`, `VIDEO_ID` and `QUERY`. Single-video mode reads the images directly from `FRAMES`.

```bash
FRAMES=examples/moving_shapes/frames/shapes
VIDEO_ID=shapes
QUERY="a red square moving right"
RUN=outputs/one-query
cite-select \
  --frames "$FRAMES" --query "$QUERY" \
  --video-id "$VIDEO_ID" --expression-id 0 \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  --profile paper --k 5 --device cpu \
  --output "$RUN/selected_frames.json"
cite-export-frames --manifest "$RUN/selected_frames.json" --frames "$FRAMES"
ls "$RUN/keyframes/$VIDEO_ID/0"
```

For several videos, use the metadata layout in the example. Each video ID names a directory under `--frames`. List its frame names and give each expression its dataset ID and `exp` text. The selector indexes the sorted frame list. Preserve those IDs and that ordering in the downstream loader, particularly when original frame numbers are nonconsecutive. [Example metadata](examples/moving_shapes/metadata.json)

## 4. Use the manifest with a backbone

The six paper backbones are pinned Git submodules. Use a Git checkout for this step. GitHub's source ZIP contains the selector and example, but the backbone directories in that ZIP are empty. Fetch the two with CITE adapters or initialize all six.

```bash
# Sa2VA and UniPixel
git submodule update --init third_party/Sa2VA third_party/UniPixel

# All six source checkouts
git submodule update --init
```

Install each backbone in its own upstream environment. Follow the adapter guide for Sa2VA or UniPixel to pass the manifest, model checkpoint and ordered frames. SAMA, SPARROW, VideoGLaMM and VideoLISA are included as upstream source references. [Sa2VA and UniPixel instructions](integrations/README.md) · [Backbone revisions and entry points](docs/backbones.md)

## Check the selector

After installation, run `python -m unittest discover -s tests -v`. The tests use synthetic embeddings to check that late evidence can exclude frame zero and that short clips return distinct positions. They run without downloading a model. The two-query quickstart above exercises the actual CLIP encoder. On the full Ref-DAVIS17 validation split, fresh Sa2VA-4B inference with the `archive` profile scored **77.22 J&F** across 244 expressions, reproducing the paper’s **77.2**. [Results and reproduction commands](docs/reproduction.md#run-the-full-ref-davis17-benchmark)

## Which selector profile to use

`--profile archive` regenerated **all 244 archived five-frame lists** on Ref-DAVIS17 validation. Use it to reproduce the Sa2VA-4B result on this split. It follows the inspected Sa2vaNew selector, including radius 2 and separate color, texture and material groups. The default, `--profile paper`, reconstructs the manuscript settings, including radius 1 and pooled appearance cues. It matched 7 of 56 archived lists on the four-video pilot. The exact historical generator revision remains unresolved. [Profile definitions](docs/method.md) · [Full benchmark and commands](docs/reproduction.md#run-the-full-ref-davis17-benchmark)

## Citation
If you find SENTRY useful in your research, please consider citing our paper:

```bibtex
@inproceedings{araia2027cite,
  title={CITE: Complementary and Irreplaceable Temporal Evidence for Keyframe Selection},
  author={Araia, Awet and Alansari, Mohamad and Michael, Yonathan and Mahapatra, Dwarikanath and Henschel, Andreas and Werghi, Naoufel and Javed, Sajid},
  booktitle={IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2027}
}
```
Awet Araia, Mohamad Alansari and Yonathan Michael contributed equally. The manuscript also lists Dwarikanath Mahapatra, Andreas Henschel, Naoufel Werghi and Sajid Javed. [Citation metadata](CITATION.cff)

## Licensing

License terms for the original CITE selector and the example frames are pending confirmation from the rights holders. The repository includes the upstream notices for the two backbone patches. [Backbone licenses and patch attribution](docs/backbones.md)
