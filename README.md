# IDAB: Generation State-Aware Deepfake Detection under Heterogeneous Generation Pipelines

IDAB stands for **Inconsistency-Driven Attention Bilinear Modeling**. It addresses deepfake videos whose temporal segments can originate from different generation, editing, or post-processing pipelines. IDAB learns to recognize the generation source of each frame and detect source transitions between consecutive frames.

## HGP-DF dataset and sample annotations

We constructed the **Heterogeneous Generation Pipeline Deepfake Dataset (HGP-DF)** from FaceForensics++ by recombining temporal segments from different versions of the same source video. The benchmark described in the paper contains 5,500 videos and 550,000 frames, including 1,000 single-state videos and 4,500 videos with heterogeneous generation pipelines. The six frame labels are `OR` (original), `DF` (DeepFakes), `F2F` (Face2Face), `FS` (FaceSwap), `FSh` (FaceShifter), and `NT` (NeuralTextures). A transition is labeled positive when consecutive frames have different source labels.

The repository includes a subset of sample JSON annotations under [`HGP/`](HGP/), with examples from the training, validation, and test splits.

- [`HGP/HGP-figures/`](HGP/HGP-figures/) contains per-example `frame_label.json`, `video_label.json`, and `segments.json` files. They record frame-level source labels, the sources present in the video, and the labeled temporal segments, respectively.
- [`HGP/HGP-videos/`](HGP/HGP-videos/) contains example videos and their companion JSON annotations.

**For access to the full HGP-DF dataset, email [1289741281@qq.com](mailto:1289741281@qq.com).**

## Model

IDAB uses an EfficientNet-B4 backbone to extract texture and global semantic features. Its main modules are:

| Module | Role |
| --- | --- |
| Generation State Perception Module (GSPM) | Estimates generation state changes from differences between adjacent frame features. |
| Generation State Enhancement Module (GSEM) | Uses state attention to refine local texture features. |
| Generation State Fusion Module (GSFM) | Fuses local texture and global semantic features using state-guided bilinear interactions. |
| Generation State Aggregation Module (GSAM) | Aggregates state-aware frame features into temporal tokens. |
| Generation State Reasoning Transformer (GS-Former) | Models relationships between the aggregated temporal tokens. |

The dual-task setup jointly supervises frame-level source recognition and adjacent-frame transition prediction.

## Experimental setup

The main experiments use 16 uniformly sampled frames per video at 256 × 256 pixels, a batch size of 4, and AdamW with a learning rate of `3e-4` and weight decay of `5e-4`. Training runs for up to 40 epochs with a three-epoch linear warm-up, cosine learning-rate decay, and early stopping after 15 epochs without improvement in validation loss.

## Repository contents

| Path | Contents |
| --- | --- |
| [`models/idab.py`](models/idab.py) | Model import entry point for `from models.idab import IDAB`. |
| [`models/idab_v2.py`](models/idab_v2.py) | Model implementation and loss functions. |
| [`configs/idab.yaml`](configs/idab.yaml) | Example model and training configuration. The experimental settings above describe the manuscript runs. |
| [`utils/`](utils/) | Data loading, transforms, training utilities, and metrics. |
| [`IDAB.pth`](IDAB.pth) | Model checkpoint. |
| [`requirements.txt`](requirements.txt) | Python dependencies. |

Install the Python dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Citation

If you use the model or dataset in your research, please cite the manuscript *IDAB: Generation State-Aware Deepfake Detection under Heterogeneous Generation Pipelines*.
