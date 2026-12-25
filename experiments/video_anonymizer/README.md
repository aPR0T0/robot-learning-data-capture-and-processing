# Video anonymizer for first-person robot-learning footage

Hides **faces, phones, payment QR codes, bank cards, phone numbers and number plates** inside their own outline.
Leaves **hands, tools, coordinates and machine displays** visible, because that is what a robot learns from.

[![Flowchart: find, decide, hide](flowchart/flowchart.png)](flowchart/index.html)

`flowchart/index.html` is the interactive version: open it locally and hover over or click a box.

## Use

Needs Linux, `ffmpeg` and an NVIDIA GPU with about 32 GB (tested on RTX PRO 4500 Blackwell).

```bash
bash setup.sh                                                        # .venv + public models, about 3.5 GB of downloads
unset LD_LIBRARY_PATH                                                # a system CUDA would shadow the one PyTorch ships
bash keyframes.sh in.mp4 key.mp4                                     # optional: keyframes only, much less to process
.venv/bin/python anonymize.py key.mp4 out.mp4 --stills               # keyframe video
.venv/bin/python anonymize.py in.mp4 out.mp4                         # every frame
```

The first run on a new GPU type takes about 5 minutes longer: it builds the TensorRT engines.

You get `out.mp4` with the same number of frames, and `out.mp4.review.json`: everything the models were unsure about, with time,
place and reason. **No detector finds everything. Do not release a clip marked `NEEDS REVIEW` before a person has looked.**
A clip marked `clear` can still hold something no model noticed. Audio and metadata are dropped. Side-by-side stereo is recognised by its shape.

## How it decides

| | rule |
|---|---|
| face | two models look; it needs a head around it, or it is a fist, bowl or shoe. Stays covered while the head is in view |
| hand | cut out of every blur. A tiny "hand" inside a face is an ear and stays covered |
| phone, QR, card | detector trained here, outline by SAM 2.1. A very large "phone" is usually a laptop: review list |
| number | every long line is read. Phone and card numbers are hidden; `X +0123.456`, speeds and sizes are not |
| plate | must read like a plate, or be a sure hit too blurred to read |

## Measured

| test | result |
|---|---|
| made-up items pasted into real frames, 512 cases | QR 127/128, cards 128/128, phone numbers 127/128 hidden; 122/128 machine displays fully untouched |
| 33 hand-checked hard faces in first-person frames | 29 covered. Missed: two in glare or cut off, one tiny face on a laptop screen, one half behind a hand |
| area blurred | 1.2 % on average over 427 hard frames, 0.3 % on a normal work clip |
| speed, 4 GPUs, 3840×1200 stereo | keyframes at 2 per second: 7× realtime. Every frame: about 1×, below that in crowds |

The rules were tuned on the same face frames, so expect somewhat worse on new footage. The item test uses drawn items, not real cards or QR codes.
**Weakest spot:** dark phones lying face down. They score low and often end up on the review list, or are missed.

## Files

`anonymize.py` decode, split over GPUs, encode · `precise.py` models and rules · `detectors.py` TensorRT wrappers · `mp4.py` writer ·
`synth.py`, `train_items.py`, `test_items.py` made-up items, training, known-answer test · `models/items` trained checkpoint (41 MB) ·
`flowchart/build.py` rebuilds the diagram. `--mode wide` is an older, faster and much coarser version (`WIDE=1 bash setup.sh`).

Training and testing need your own frames, listed in `data/backgrounds.json` as `{"train": [...], "val": [...]}`. No footage is included here.

## Models

[DEIMv2 wholebody34 / wholebody49](https://github.com/PINTO0309/PINTO_model_zoo) (Apache-2.0) ·
[SAM 2.1 tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) (Apache-2.0) ·
[PP-OCRv5](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx) (Apache-2.0) ·
[D-FINE-S](https://huggingface.co/ustc-community/dfine-small-obj365) (Apache-2.0), fine-tuned here with [COCO](https://cocodataset.org) phones ·
[YOLOv9-t plates](https://github.com/ankandrew/open-image-models) (MIT).
Related: [EgoBlur](https://github.com/facebookresearch/EgoBlur), faces and plates for first-person video.
