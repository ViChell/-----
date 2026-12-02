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