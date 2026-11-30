# CITE

**Complementary and Irreplaceable Temporal Evidence for Keyframe Selection**

Accepted at WACV 2027. [Official conference listing](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers)

CITE chooses a small set of video frames for a referring expression such as *a red square moving right*. It uses a frozen CLIP encoder, frame differences and a greedy selection rule to pick frames that support different parts of the expression. The output is a JSON manifest of frame positions. A downstream referring video object segmentation model can use those positions for reasoning and still produce masks for the full video.

## 1. Install the selector

On GitHub, copy the HTTPS clone URL from **Code**. Replace `REPOSITORY-URL` below with that URL. If you already have a checkout, start with the virtual environment commands in its root. The selector requires Python 3.10+.

```bash
git clone "REPOSITORY-URL" CITE
cd CITE
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cite-select --help
```

The first selection loads `openai/clip-vit-large-patch14` from Hugging Face. For offline use, pass `--model /path/to/local/clip-snapshot` pointing to the model weights, processor and tokenizer. The selector runs on CPU or CUDA independently of the six downstream repositories.

## 2. Select frames for the included video

The example contains 12 numbered frames. A blue circle appears early in the clip and a red square moves right later. Run both expressions together to reuse the image embeddings and motion measurements.

```bash
cite-select \
  --frames examples/moving_shapes/frames \
  --metadata examples/moving_shapes/metadata.json \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  --profile paper --k 5 --device cpu \
  --output outputs/shapes.json \
  --debug outputs/shapes-debug.json
cat outputs/shapes.json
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

Position `0` is the first frame. The debug file records the filenames, parsed cues, candidate frames and greedy choices. Use the manifest as input to a backbone and the debug file to inspect the selector.

## 3. Select frames for your own expression

Put decoded frames for one clip in a directory, with zero-padded names in temporal order. Set `FRAMES` to that directory and supply the original expression.

```bash
FRAMES=examples/moving_shapes/frames/shapes
cite-select \
  --frames "$FRAMES" --query "a red square moving right" \
  --video-id shapes --expression-id 0 \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  --profile paper --k 5 --device cpu \
  --output outputs/one-query.json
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

Awet Araia, Mohamad Alansari and Yonathan Michael contributed equally. The manuscript also lists Dwarikanath Mahapatra, Andreas Henschel, Naoufel Werghi and Sajid Javed. [Citation metadata](CITATION.cff)

## Licensing

License terms for the original CITE selector and the example frames are pending confirmation from the rights holders. The repository includes the upstream notices for the two backbone patches. [Backbone licenses and patch attribution](docs/backbones.md)
