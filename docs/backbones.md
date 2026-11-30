# Backbone source checkouts

CITE provides selected-frame adapters for **Sa2VA** and **UniPixel**. The other four submodules supply the upstream code for backbones discussed in the manuscript. You can generate a CITE frame manifest independently of all six. [Adapter setup and usage](../integrations/README.md)

Run this command from the CITE repository root to fetch the two adapter bases.

```bash
git submodule update --init third_party/Sa2VA third_party/UniPixel
```

To populate every checkout and display its exact revision, use the following commands.

```bash
git submodule update --init --recursive
git submodule status
```

## Pinned revisions

Sa2VA and UniPixel are pinned to the base revisions of the inspected research checkouts. The four source references use public upstream revisions selected for this repository. Checkpoint acquisition and runtime setup belong to each backbone's documentation.

| Backbone | Role | Upstream commit | Repository license at this revision |
| --- | --- | --- | --- |
| Sa2VA | CITE adapter | [06912e2a6a10](https://github.com/bytedance/Sa2VA/tree/06912e2a6a1058a46425082338f630be8b5530e5) | [Apache-2.0](https://github.com/bytedance/Sa2VA/blob/06912e2a6a1058a46425082338f630be8b5530e5/LICENSE) |
| UniPixel | CITE adapter | [bb15fce5e419](https://github.com/PolyU-ChenLab/UniPixel/tree/bb15fce5e4197484157b0bcee12cf44ea18e2deb) | [BSD-3-Clause](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/LICENSE) |
| SAMA | Upstream source | [88bb3144177e](https://github.com/sunye23/SAMA/tree/88bb3144177e540e21c6efef73449237eb1005c5) | [Apache-2.0](https://github.com/sunye23/SAMA/blob/88bb3144177e540e21c6efef73449237eb1005c5/LICENSE) |
| VideoGLaMM | Upstream source | [7e8aba263179](https://github.com/mbzuai-oryx/VideoGLaMM/tree/7e8aba263179941b831807351d88928e543af492) | [Apache-2.0 in the code directory](https://github.com/mbzuai-oryx/VideoGLaMM/blob/7e8aba263179941b831807351d88928e543af492/VideoGLaMM/LICENSE) |
| SPARROW | Upstream source | [44f25b1de0a5](https://github.com/RISys-Lab/SPARROW/tree/44f25b1de0a5835b4d778f4827efdd2733deb7f4) | No license file in this revision |
| VideoLISA | Upstream source | [146f2bca25c9](https://github.com/showlab/VideoLISA/tree/146f2bca25c9bba18e754bd77b1454fa27cfb6ce) | [Apache-2.0](https://github.com/showlab/VideoLISA/blob/146f2bca25c9bba18e754bd77b1454fa27cfb6ce/LICENSE) |

## Source attribution for the patches

- **Sa2VA.** The CITE patch adds selected-frame conditioning to the chat model and SAM2. Sa2VA's repository license is Apache-2.0. The chat model file also carries an InternVL header crediting OpenGVLab (2024) and specifying the MIT License. [Patch](../integrations/sa2va-selected-frames.patch) · [Chat model header](https://github.com/bytedance/Sa2VA/blob/06912e2a6a1058a46425082338f630be8b5530e5/projects/sa2va/hf/models/modeling_sa2va_chat.py#L1-L5) · [SAM2 source](https://github.com/bytedance/Sa2VA/blob/06912e2a6a1058a46425082338f630be8b5530e5/projects/sa2va/hf/models/sam2.py) · [Sa2VA license copy](../integrations/licenses/Sa2VA-Apache-2.0.txt) · [InternVL license copy](../integrations/licenses/InternVL-MIT.txt) · [InternVL license source](https://github.com/OpenGVLab/InternVL/blob/2410d1dbf208f0e799459aff9376e5747dbf41a2/LICENSE)
- **UniPixel.** The CITE patch extends the segmentation evaluator and the Qwen2.5-VL model to accept selected frame positions. Both source files credit Ye Liu (2025) and specify the BSD-3-Clause License. [Patch](../integrations/unipixel-selected-frames.patch) · [Segmentation evaluator](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/unipixel/eval/infer_seg.py) · [Model source](https://github.com/PolyU-ChenLab/UniPixel/blob/bb15fce5e4197484157b0bcee12cf44ea18e2deb/unipixel/model/qwen2_5_vl.py) · [UniPixel license copy](../integrations/licenses/UniPixel-BSD-3-Clause.txt)

## Upstream inference paths

The links open files at the pinned upstream commits. To find the same files locally, use the path after the commit hash under `third_party/<backbone>/`. They identify where each of the four upstream models handles video frames.

- **SAMA.** The MeViS launcher selects `ref_vos_eval_st.py`. That evaluator passes the dataset item's images and formatted text prompt to `model.predict_forward`. [MeViS launcher](https://github.com/sunye23/SAMA/blob/88bb3144177e540e21c6efef73449237eb1005c5/scripts/inference/eval_mevis.sh) · [Referring-video evaluator](https://github.com/sunye23/SAMA/blob/88bb3144177e540e21c6efef73449237eb1005c5/projects/llava_sam2/evaluation/ref_vos_eval_st.py)
- **VideoGLaMM.** The MeViS evaluator calls `preprocess_vision` on each clip. Follow the encoder frame indices and SAM inputs inside that function when tracing the two video paths. [MeViS evaluator](https://github.com/mbzuai-oryx/VideoGLaMM/blob/7e8aba263179941b831807351d88928e543af492/VideoGLaMM/eval_mevis.py) · [Video preprocessing](https://github.com/mbzuai-oryx/VideoGLaMM/blob/7e8aba263179941b831807351d88928e543af492/VideoGLaMM/chat.py)
- **SPARROW.** The Ref-DAVIS17 evaluator prepares encoder frames, SAM inputs and optional target-specific tracked features before producing masks for a clip. [Ref-DAVIS17 inference](https://github.com/RISys-Lab/SPARROW/blob/44f25b1de0a5835b4d778f4827efdd2733deb7f4/eval/eval_referdavis_infer.py)
- **VideoLISA.** The Ref-DAVIS17 launcher specifies 32 sparse and 4 dense frames. In the evaluator, `get_sparse_indices` samples positions in the video and `get_dense_indices` selects positions within that sparse sequence. [Ref-DAVIS17 launcher](https://github.com/showlab/VideoLISA/blob/146f2bca25c9bba18e754bd77b1454fa27cfb6ce/evaluation/refdavis/run_inference_refdavis.sh) · [Frame indexing](https://github.com/showlab/VideoLISA/blob/146f2bca25c9bba18e754bd77b1454fa27cfb6ce/evaluation/refdavis/inference_davis.py)
