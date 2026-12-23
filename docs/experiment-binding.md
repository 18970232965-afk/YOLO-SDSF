# Reproducing the YOLO-SDSF experiments

Follow the [README](../README.md) to install dependencies and prepare the data. Run `python reproduce.py list` from the repository root to view the presets. For each dataset, train the `full` variant with `reproduce.py train`, then pass its `best.pt` to `reproduce.py eval` using `--weights`.

All three presets use the [full-depth model](../configs/models/v8/yolov8l-ours.yaml) with six C2f repeats at each of P3 and P4. Both trainable HSDCF gains start at 0.35. The release includes source code and configurations but no datasets, trained weights, or third-party baseline implementations.

## Checkpoint selection and evaluation

Select the checkpoint with the highest validation score. The epochs below refer to the original runs.

| Preset | Classes | Best / total epochs | Validation score | Reporting split | COCO `maxDets` |
| --- | ---: | ---: | --- | --- | ---: |
| `visdrone/full` | 10 | 88/100 | COCO AP at 100 detections | val (548 images) | 100 |
| `carpk/full` | 1 | 79/100 | COCO AP at 300 detections | val (459 images) | 300 |
| `vedai/full` | 8 | 110/150 | 0.9 × mAP50–95 + 0.1 × mAP50 | test (126 images) | 300 |

CARPK uses the same split for selection and reporting. VEDAI uses a separate test split and the supplied seed-42 split manifest. All presets export up to 300 detections per image after NMS. COCO scoring uses the dataset-specific `maxDets` limits above.

## Reference results

Multiply the COCO metrics in `coco_metrics.json` by 100 to compare them with the reported percentages below.

| Dataset | AP | AP50 | AP-small | AP-medium |
| --- | ---: | ---: | ---: | ---: |
| VisDrone | 30.04 | 48.90 | 21.44 | 41.79 |
| CARPK | 69.51 | 96.28 | 37.15 | 70.41 |
| VEDAI | 39.06 | 64.34 | 40.38 | 30.76 |

VisDrone scores come from the training log and may vary slightly on re-evaluation. CARPK AP was 69.516% in the epoch 79 log and 69.5193% in the final `best.pt` evaluation. VEDAI scores come from cached test predictions.

