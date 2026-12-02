# Aerial Vehicle Detection

## Data

I extracted 91 frames from four development clips and split them by source
video. The reviewed subset contains 24 frames and 778 vehicle annotations.

| Split | Source clips | Reviewed frames | Bounding boxes |
|---|---|---:|---:|
| Train | B, C, D | 21 | 663 |
| Validation | A | 3 | 115 |

The three validation frames are consecutive and show the same interchange,
which limits the conclusions that can be drawn from validation scores.
The fifth video is reserved for final evaluation.

To reproduce the reviewed dataset, run `.\scripts\prepare_dataset.ps1`
in PowerShell from the repository root. I verified the counts above
using a clean clone of commit `7f8a82f`.

## Labels

I used a COCO-pretrained YOLO11s model to generate the initial bounding
boxes. I mapped cars, motorcycles (including scooters), buses and trucks
to a single class, `vehicle`. I included both moving and parked vehicles.

I reviewed the predictions in LabelImg against the original frames.
I added boxes for missed vehicles, removed false detections and duplicate
boxes, and adjusted box boundaries where they included shadows or cut off
part of a vehicle. I kept the original predictions separate from the
reviewed labels so I could compare them.

| Split | Clips | Frames reviewed | Boxes removed | Boxes adjusted | Final boxes |
|---|---|---:|---:|---:|---:|
| Training | B, C, D | 21 | 26 | 84 | 663 |
| Validation | A | 3 | 0 | 2 | 115 |
| Total | | 24 | 26 | 86 | 778 |

I added 495 boxes across the 21 reviewed training frames.

Missed vehicles accounted for substantial manual work. On two training
frames from clip B (`5382494_0001` and `5382494_0018`), the model returned
no detections. I found 10 and 9 vehicles, respectively. On the three
reviewed frames from clip A, I added 113 boxes and adjusted both boxes
that the model had proposed.

Per-frame counts of added, removed and adjusted boxes are recorded in
`review_log.csv` and `validation_review_log.csv`.

## Training

I fine-tuned a pretrained YOLO11s detector for three epochs on CPU using
21 training frames, a batch size of 2 and an image size of 640. The
single-class model had 9,428,179 parameters before layer fusion, exceeding
the task limit of 500,000.

On three consecutive validation frames from clip A (115 annotated objects),
the saved best checkpoint reached 11.0% precision, 9.57% recall,
2.19% mAP@0.50 and 0.502% mAP@0.50:0.95.

## Annotation baseline

On three consecutive validation frames from clip A, YOLO11s predicted
0, 1 and 1 vehicles. Manual review found 39, 35 and 41, respectively.
The mean absolute count error was 37.7 vehicles per frame. All three
frames show the same interchange, so this result describes one scene.

## Results

On three consecutive validation frames from clip A, the desktop YOLO11s baseline achieved 11.0% precision, 9.57% recall and 2.19% mAP@0.50. Visual inspection showed that many predicted boxes spanned road segments and adjacent fields, while the reference boxes marked individual vehicles. This indicates poor localization on this interchange. The three-frame sample is too small to draw conclusions about other scenes.

### Desktop baseline on the held-out clip

At a confidence threshold of 0.25, the fine-tuned YOLO11s baseline
produced 717 detections across six manually reviewed frames containing
21 annotated vehicles in total. It overcounted on every frame. Its mean
absolute count error was 116.0 vehicles per frame, compared with 28.5
for the rounded training-mean baseline and 3.5 for a constant-zero
prediction. These results cover frames sampled at 0, 1, 4, 9, 21 and
30 seconds of the held-out clip.

At a confidence threshold of 0.25 and a matching IoU threshold of 0.50,
the desktop baseline matched all 21 ground-truth boxes across the six
reviewed frames. Of 717 predictions, 21 were true positives and 696 were
false positives, giving 2.93% precision and 100% recall. False positives
accounted for the entire count error of 116 vehicles per frame.

![Ground truth and predictions at 0 seconds](examples/desktop_baseline/eval_0000.jpg)

[Watch the six-frame comparison (MP4)](examples/desktop_baseline/reviewed_frames.mp4)

The left panel shows the reviewed labels in green. The right panel shows
YOLO11s predictions in red. At 0 seconds, the model produced 88 boxes
for 2 annotated vehicles.

## Desktop baseline
|     Вибірка     | Кадри | Об’єкти | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|-----------------|------:|--------:|----------:|-------:|---------:|--------------:|
| Train — B, C, D |  21   |  663    |  17,5%    | 33,2%  |  18,2%   |    8,60%      |
| Val — A         |   3   |  115    |  11,0%    |  9,57% |   2,19%  |    0,502%     |

Extending the desktop baseline run to 20 epochs did not improve validation mAP@0.50 on clip A (2.19% for both best checkpoints), and recall dropped from 9.57% to 3.48%.

## Eval setup

The held-out clip is `13722965_2160_3840_30fps.mp4`. It contains
918 frames at 30 fps, with a resolution of 2160 × 3840 and a duration
of 30.6 seconds. Clip metadata can be reproduced with
`scripts/inspect_eval.ps1` and is recorded in `evaluation/clip_info.json`.

The source filename differs from the evaluation ID listed in the task
(`32179597`). The reported metadata describes the local file used here.

## What next

1. **Meet the 500,000-parameter limit.** I would start from the one-class model configuration and reduce the number of channels in its convolutional layers. After each change, I would build the model and count its parameters before spending time on training. Once the count was below 500,000, I would train it on the same 21 frames, check the count again in the saved weights, and compare its validation results with the desktop baseline.

2. **Measure performance by distance.** I would start with the original video and check whether the camera’s field of view is known. I would record each vehicle’s box size and the reference vehicle length used to estimate its distance. I would flag estimates close to the 200 m boundary and show how many boxes change groups when the assumptions change. To measure false alarms per minute and time to first detection, I would review a continuous segment, record when each vehicle first appears and when it is first detected, and count false alarms over the reviewed duration. The six isolated frames reviewed so far are enough for a frame-by-frame check; timing requires that additional review.