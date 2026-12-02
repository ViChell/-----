# Aerial vehicle detection — test task

One class, `vehicle`. The submitted detector,
`weights/compact_yolo11_437k.pt`, has **437,707 parameters**
(`scripts/count_params.py`). It meets the size limit but does not yet work
on the held-out clips: recall is 0.01 at 0–200 m and 0.00 at 200–400 m.
*Results* explains why. Commands are in [RUN.md](RUN.md).

**Timeline.** The first 8 hours (commits up to `3e9a656`) produced the
frames, labels for 24 development and six held-out frames, and a YOLO11s
baseline. The compact model, the other held-out labels, the far-range clip
and the distance metrics were added afterwards in about 4 hours, with an AI
coding assistant (Claude Code): it wrote the scripts, found and pre-labelled
the far-range clip and did the second-pass review of held-out labels. I
checked the result on rendered overlays.

## Data

| Clip | Role | Labelled / extracted | Boxes | Median box |
|---|---|---:|---:|---:|
| A, Pexels 8968356 | validation | 3 / 19 | 115 | 11 px |
| B, Pexels 5382494 | training | 6 / 31 | 66 | 14 px |
| C, Pexels 8457857 | training | 6 / 17 | 105 | 55 px |
| D, Pexels 3405804 | training | 9 / 24 | 492 | 31 px |
| Pexels 32179597 | held-out | 31 / 31 | 87 | 126 px |
| Mixkit 41389 | held-out, far | 10 / 10 | 127 | 8 px |

Frames are sampled at 1 per second and split by clip. *Median box* is the
longer box side after the frame is resized to 1280 px, the size the
detector sees. Clip A is a weak validation set: three consecutive frames of
one interchange.

The held-out clip, Pexels video 32179597, is a top-down shot: by the
distance model below, every vehicle is 17–61 m from the camera. For the
200–400 m bin (rule 4) I added [Mixkit 41389](https://mixkit.co/free-stock-video/aerial-view-of-a-road-that-crosses-through-nature-41389/),
which looks along a motorway. It was picked from its thumbnail before any
model was run on it.

## Labels

A vehicle is a car, van, pickup, truck (with its attached trailer), bus or
motorcycle, moving or parked, with at least about a quarter of it in the
frame. Detached trailers, bicycles, pedestrians and far-clip vehicles
narrower than about 9 px are not labelled. All pre-label models use COCO
weights.

| Set | Pre-label model | Proposed | Added | Removed | Adjusted | Final |
|---|---|---:|---:|---:|---:|---:|
| Training, 21 frames | YOLO11s, 640 px | 194 | 495 | 26 | 84 | 663 |
| Validation, 3 frames | YOLO11s, 640 px | 2 | 113 | 0 | 2 | 115 |
| Held-out, first 6 | YOLO11s, 640 px | 1 | 21 | 1 | 0 | 21 |
| Held-out, other 25 | RT-DETR-x, 1280 px | 44 | 24 | 2 | 0 | 66 |
| Far clip, 10 frames | YOLO11x, 1280 px tiles | 123 | 18 | 14 | 15 | 127 |

**The first pre-label model was the wrong choice.** YOLO11s at 640 px
proposed a quarter of the training boxes and almost nothing on clip A, so
about five of the eight hours went into drawing boxes by hand. The cause is
resolution: a 3840 px frame shrunk to 640 px leaves a car 10–25 px long. In
the follow-up, YOLO11x on 1280 px tiles proposed 109 of the 127 final
far-clip boxes.

- **Development labels:** one pass in LabelImg at full resolution
  (`review_log.csv`, `validation_review_log.csv`). A later spot check of two
  frames found a box on a billboard and at least four unlabelled vehicles
  (`qa/label_issues.csv`). They are not fixed: these labels need a second
  pass.
- **Held-out labels:** every pre-label was reviewed on zoomed views.
  Decisions are in `review_decisions.json`, and `scripts/apply_review.py`
  rebuilds the labels from them. The final labels are rendered in
  `examples/gt_review/`.

## Training

**Baseline (first 8 hours).** YOLO11s fine-tuned from COCO weights has
9,428,179 parameters, 19 times over the limit. A review after the 8 hours
showed that it had barely trained: with `batch=2` Ultralytics accumulates
gradients up to a nominal batch of 64, so 3 epochs over 21 frames gave
2 optimizer steps and the 20-epoch run gave 8. My earlier conclusion that
longer training did not help was wrong.

**Compact model.** `models/yolo11-vehicle-437k.yaml` is the YOLO11 layout
with one change: `max_channels` is 192 instead of 1024, so no layer has more
than 48 channels. No pretrained weights fit this shape, so it trains from
scratch (`scripts/train_compact.py`): up to 150 epochs with early stopping
(patience 50), image size 1280, batch 4 with `nbs=4`. Training stopped at
epoch 110 after about 60 minutes on a laptop CPU, with one resume from `last.pt` after a power cut at epoch 52.

**Model selection (rule 1).** The plan was to choose the checkpoint and the
threshold on clip A. After training, AP@0.5 on clip A was at most 0.035 for
every checkpoint, against up to 0.81 on the training frames, and its
F1-optimal threshold (0.06) gave about 117 false positives per training
frame. Before any held-out run I changed `scripts/select_compact.py` to
score all 24 development frames (commit `08b2459`). It chose `last.pt`
(epoch 110, AP@0.5 0.69) and threshold 0.39 (precision 0.82, recall 0.67). These numbers are
optimistic: 21 of the 24 frames were trained on.

## Eval setup

- **Frames and matching.** Both held-out clips at 1 frame per second:
  41 frames, 214 boxes, 27 vehicle tracks. Predictions at or above the
  threshold are matched to ground truth greedily by confidence at IoU ≥ 0.5.
- **Distance.** `d = f · S / s`: `s` is a box side in pixels, `S` its assumed
  real size, `f = (long side / 2) / tan(FOV / 2)`. I assume a 73.7° field of
  view along the long side (24 mm equivalent, typical for DJI drones); the
  real cameras are unknown. In the top-down clip the longer box side is the
  vehicle length, 4.5 m. In the far clip vehicles are seen end-on, so I use
  the box width, 1.8 m. Trucks and buses are estimated closer than they are.
- **Bins.** Ground truth and true positives count in the bin of the
  ground-truth box, false positives in the bin of the predicted box. The
  11 boxes beyond 400 m are ignored, with any predictions matched to them.
  False positives per minute = FP × 60 / 41.
- **Time to first detection.** From a vehicle's first labelled frame to the
  first frame where it is detected (`evaluation/tracks_gt.csv`), so the
  resolution is 1 s.
- **Sensitivity.** With a field of view of 65° or 84°, or vehicle sizes 11%
  smaller or larger, 7 to 25 of the 214 boxes change bin.

## Results

| Metric | 0–200 m | 200–400 m |
|---|---:|---:|
| Recall, TP / (TP + FN) | 0.01 (1/136) | 0.00 (0/67) |
| Precision, TP / (TP + FP) | 0.01 (1/135) | 0.00 (0/6) |
| False positives per minute | 196.1 | 8.8 |
| Time to first detection, s | 3.0 (1 of 19 tracks) | none (0 of 6 tracks) |

**The compact model does not work on the held-out clips:** mAP@0.5 over
both bins is **0.002**. It was run on them once, with the checkpoint and
threshold already fixed. A lower threshold would not help: at confidence
0.001 the model still matches only 42 of the 214 labelled boxes.

**The cause is object scale** (*Median box* in *Data*). The model trained on
vehicles 18–73 px long (10th–90th percentile). In the top-down held-out clip
they are 72–157 px, and the model draws small boxes on windscreens and
bumpers (image below). In the far clip the median is 8 px, and only the cab
of the nearest truck gets a box. Training from scratch on 21 frames from
three scenes left it nothing else to go on.

The YOLO11s baseline (9.4M parameters, 640 px) on the same frames: recall
0.91 and 0.00, precision 0.03 and 0.00, mAP@0.5 0.167, about 120 boxes per
frame.

<img src="examples/compact/eval_0009_crop.jpg" width="560">

Part of held-out frame `eval_0009`: ground truth on the left, the compact
detector on the right. Full panels and demo videos are in
`examples/compact/`
([held-out clip](examples/compact/demo_pexels_32179597.mp4),
[far clip](examples/compact/demo_mixkit_41389.mp4)).

## Next steps

**What I would do differently with the same 8 hours.** Build the sub-500k
model and the distance metric script first, on a handful of frames. Derive
the vehicle sizes to cover from the distance bins (about 130 px at 30 m down
to under 10 px at 400 m, at 1280 px) and pick clips to match. Test the
pre-label model on tiles first.

**What I would do next, in this order.**

1. Validation that can fail early: clip A, the only unseen development clip,
   scored AP@0.5 0.002 and I blamed its 11 px vehicles. Validate on a clip
   with target-like vehicle sizes.
2. Cover the size range: train on native-resolution tiles with random
   rescaling and run tiled inference. At 1280 px a car at 300 m is about
   5 px wide.
3. More scenes: label the 67 extracted development frames, and do a second
   pass over the existing labels.
4. A better start than random weights: distil from a COCO-pretrained
   teacher, on a GPU.
5. A new held-out clip: these two have now shaped my diagnosis and are no
   longer a clean test.
