# How to run

```
pip install -r requirements.txt
powershell .\scripts\prepare_dataset.ps1       # builds dataset_v1 from frames/ and manual_review/
python scripts/train_compact.py                 # about 1 hour on a laptop CPU; --resume <last.pt> continues an interrupted run
python scripts/select_compact.py                # checkpoint and threshold from the 24 development frames
python scripts/predict_frames.py --weights weights/compact_yolo11_437k.pt --images evaluation/frames_1fps --out evaluation/predictions/compact/pexels_32179597
python scripts/predict_frames.py --weights weights/compact_yolo11_437k.pt --images evaluation/far_clip/frames_1fps --out evaluation/predictions/compact/mixkit_41389
python scripts/evaluate_distance.py --pred evaluation/predictions/compact   # writes evaluation/distance_metrics.json
```

Other scripts:

- `scripts/prelabel.py`: initial labels from a COCO detector, optionally on tiles.
- `scripts/apply_review.py`: rebuilds reviewed labels from pre-labels and review decisions.
- `scripts/link_tracks.py`: vehicle tracks for time to first detection.
- `scripts/render_gt_review.py`: overlay images of the held-out ground truth.
- `scripts/make_compact_demo.py`: demo videos and comparison panels (needs the source videos in the repository root).
- `scripts/count_params.py`: parameter count of a model file.

The source videos are not in the repository. Download them from the pages named in the README
and place them in the repository root; frames used for training and evaluation are committed.

## Source videos

| File in the repository root | Source |
|---|---|
| `8968356-hd_1920_1080_30fps.mp4` | https://pexels.com/video/8968356 (clip A, HD download) |
| `5382494-uhd_3840_2160_24fps.mp4` | https://pexels.com/video/5382494 (clip B) |
| `8457857-uhd_3840_2160_24fps.mp4` | https://pexels.com/video/8457857 (clip C) |
| `3405804-uhd_3840_2160_30fps.mp4` | https://pexels.com/video/3405804 (clip D) |
| `13722965_2160_3840_30fps.mp4` | https://pexels.com/video/32179597 (held-out), MD5 `3d52a2e8b37f61945fcb60b6ef59a05e` |
| `mixkit_41389_2160.mp4` | https://assets.mixkit.co/videos/41389/41389-2160.mp4 (far-range clip), MD5 `fcaf95fe3c4e051eb397a07e428fac1a` |

Frames are extracted at 1 frame per second, for example:

```
ffmpeg -i mixkit_41389_2160.mp4 -vf "select=not(mod(n\,24))" -fps_mode vfr -q:v 2 -start_number 0 evaluation/far_clip/frames_1fps/far_%04d.jpg
powershell .\scripts\extract_eval_frames.ps1
```

Pre-labels for the held-out clips were produced with:

```
python scripts/prelabel.py --model rtdetr-x.pt --imgsz 1280 --images evaluation/frames_1fps --out evaluation/prelabels
python scripts/prelabel.py --model yolo11x.pt --tile 1280 --imgsz 1280 --images evaluation/far_clip/frames_1fps --out evaluation/far_clip/prelabels
```
