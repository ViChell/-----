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