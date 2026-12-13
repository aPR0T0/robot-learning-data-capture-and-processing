# Hand-in-frame pre-check (MobileNetV4-Conv-Small)

Answers one question per frame: **is a hand visible?** Use it as a cheap pre-check before running the
heavier hand trackers (MediaPipe / Comic / Nano Banana) or before keeping a capture clip.

- Model: `timm` `mobilenetv4_conv_small.e2400_r224_in1k`, fine-tuned as a binary classifier, 224 px, 2.5 M params.
- Checkpoint: [`checkpoints/mnv4s_hand_v2.pt`](checkpoints/mnv4s_hand_v2.pt) (10 MB, sha256 `c0040907…3b84c`).
- Accuracy: **92.2 %** on COCO, **97.6 %** on first-person kitchen video (EPIC-KITCHENS VISOR), **41/42** frames on a
  hand-labelled cooking video.
- Speed: **~45 FPS on 8 CPU threads for live 720p frames** (no GPU needed), more details below.

```mermaid
flowchart LR
  subgraph data["1 · data (open, labelled)"]
    A["COCO-WholeBody<br/>hand boxes, 3rd person"] --> P1["prepare.py<br/>hand / no-hand / drop"]
    B["EPIC-KITCHENS VISOR<br/>hand masks, 1st person"] --> P2["prepare_visor.py<br/>full frame + hand-free crop + hand crop"]
  end
  subgraph train["2 · train (GPU)"]
    P1 --> T["train.py<br/>MobileNetV4-Conv-Small, ImageNet init<br/>BCE, AdamW, one-cycle, 8 epochs"]
    P2 --> T
    T --> C[("checkpoints/<br/>mnv4s_hand_v2.pt")]
  end
  subgraph infer["3 · inference (CPU or GPU)"]
    V["camera frame / video"] --> D["detector.py · HandPresence<br/>resize 224² → model → sigmoid"]
    C --> D
    D --> S["median smooth (5 frames)<br/>p ≥ 0.5 → HAND"]
    S --> O1["infer_video.py<br/>annotated MP4 + per-frame CSV"]
    S --> O2["your pipeline:<br/>skip frames / clips with no hands"]
  end
```

## 1 · Install (one line)

```bash
pip install torch timm opencv-python-headless "imageio[ffmpeg]"
```

Training also needs `pyarrow "huggingface_hub[hf_transfer]"`.

## 2 · Inference (uses the checkpoint in this folder)

Annotated video (HAND DETECTED / NO HAND + p(hand) + timeline) and a per-frame CSV:

```bash
python infer_video.py --video in.mp4 --out out.mp4
```

Pass `--device cpu` to force the CPU. `--smooth 1` turns smoothing off and `--thr 0.5` sets the decision threshold.

From Python, as a pre-check:

```python
from detector import HandPresence
det = HandPresence()                 # loads checkpoints/mnv4s_hand_v2.pt, cuda if available
visible, p = det.is_hand(frame_rgb)  # one HxWx3 uint8 RGB frame
probs = det.predict(list_of_frames)  # batched, one p(hand) per frame
```

Score against hand labels: `python score_video.py --pred out.csv --gt videos/salad_groundtruth.json`

## 3 · Expected FPS

Measured with `python benchmark.py --device cpu --threads N` on a GCP n2-standard-8 (Xeon 2.8 GHz, 4 cores /
8 threads). "frame" includes resizing a 1280×720 frame and normalizing it, i.e. what a live camera loop pays.

| CPU threads | live, 1 frame at a time | batched (16 frames) | model only, batch 1 |
|---|---|---|---|
| 8 | **45 FPS** (22 ms) | 112 FPS | 71 FPS |
| 4 | 54 FPS (18 ms) | 57 FPS | 79 FPS |
| 1 | 35 FPS (28 ms) | 44 FPS | 52 FPS |

Classifying a whole video file (decode + classify, 8 threads) runs at **52 FPS**, faster than real time for 30 FPS
video. Rendering the annotated MP4 adds drawing and H.264 encoding: a 94 s 720p video takes about 3.5 min on CPU.
GPU FPS was not measured because L4s were out of stock when this was benchmarked. On a GPU, decoding and resizing
frames limit the speed, not the model. Run `python benchmark.py` on any GPU machine to measure it.

## 4 · Reproduce training (GPU VM, ~1 h on one L4)

```bash
python prepare.py --out ~/data/hands --train-shards 20
```

```bash
python prepare_visor.py --out ~/data/visor
```

```bash
python train.py --data ~/data/hands,~/data/visor --out runs/mnv4s_v2 --epochs 8
```

| step | data | output |
|---|---|---|
| `prepare.py` | [COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody) (HF `harsh-7070/COCO-Wholebody-annotated`) | 46,785 train / 4,060 val images. Hand = a valid hand box ≥ 16 px; no hand = no hand box and no unannotated people |
| `prepare_visor.py` | [EPIC-KITCHENS VISOR](https://epic-kitchens.github.io/VISOR/) (HF `hk239/VISOR`, **CC BY-NC 4.0**) | 91,171 train / 21,676 val samples (held-out videos): full frame + hand-free crop + hand crop |
| `train.py` | both | `model.pt` (last epoch, no checkpoint picked on val) + `metrics.json` |

## Results

| | v1: COCO only | **v2: COCO + VISOR** (shipped) |
|---|---|---|
| COCO-WholeBody val (4,060) | 91.7 % (AUC 0.969) | **92.2 %** (AUC 0.971) |
| VISOR first-person val (21,676) | – | **97.6 %** (AUC 0.996) |
| Cooking video, 42 hand-labelled frames | 40.5 % | **97.6 %** |

v1 learned "a person is visible" and missed first-person and gloved hands. Adding VISOR fixed that.
Full per-epoch metrics: [`checkpoints/mnv4s_hand_v2_metrics.json`](checkpoints/mnv4s_hand_v2_metrics.json).
Test video: [USDA Spanish Tomato Salad](https://commons.wikimedia.org/wiki/File:20160722-AMS-LSC-9000_(Farmers_Market-Food_Demo-Spanish_Tomato_Salad).webm)
(public domain), labels in `videos/salad_groundtruth.json`.

**Limits.** p(hand) flickers for a few frames while a fast, blurred hand enters or leaves (the 2-s labels do
not measure this). Some COCO labels are wrong, so treat the COCO figure as approximate. Because of VISOR the
checkpoint is for **non-commercial / research use**.
