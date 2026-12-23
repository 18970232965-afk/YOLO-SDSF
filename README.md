# YOLO-SDSF — manuscript reproduction code

Companion code for *Subpixel Detail Enhancement and Semantically Guided Cross-Scale Fusion for Small Object Detection in Aerial Images*. The main model is the **full-depth YOLOv8-L YOLO-SDSF**, with SDES, HSDCF (gain initialization 0.35/0.35), and P2 multi-source fusion. The VisDrone model has 43,465,628 parameters and four detection levels (strides 4/8/16/32). The reduced-depth 08 model is not used for the manuscript's main accuracy table.

Model YAMLs use the manuscript names `SDES` (Subpixel Detail Enhancement Stem) and `HSDCF` (High-Level Semantic-Guided Decoupled Cross-Scale Fusion). The bundled runtime retains the previous class names as aliases for older YAMLs and checkpoints. The additional P2 detection branch still uses a three-input `Concat` followed by `C2f`; it is not a separate custom layer.

| Preset | Training | Checkpoint selection | Reporting |
| --- | --- | --- | --- |
| `visdrone/full` | 100 epochs, `optimizer=auto` (historical full run: SGD) | Val COCO AP at maxDet=100 | 548-image val, COCO AP100 |
| `carpk/full` | 100 epochs, AdamW, LR 0.002, momentum/beta1 0.9, warmup bias LR 0 | Val COCO AP at maxDet=300 | 459-image val (the official test split), COCO AP300 |
| `vedai/full` | 150 epochs, `optimizer=auto` | Native val fitness (0.9 mAP50–95 + 0.1 mAP50) | Separate 126-image test, COCO AP300 |

All three use scratch initialization, nominal input 640, batch 4, seed 0, three warmup epochs, weight decay 0.0005, AMP disabled, and mosaic disabled in the final 10 epochs. The saved per-run recipes take precedence for dataset-specific settings. See [manuscript-to-run bindings and outstanding discrepancies](docs/experiment-binding.md) before using the package as submission evidence.

## Install and check

Use Python 3.10 in an isolated environment. The historical runtime used PyTorch 2.11.0, torchvision 0.26.0, and CUDA 12.8; for a CPU-only environment change the wheel index to `https://download.pytorch.org/whl/cpu`.

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python reproduce.py list
python reproduce.py smoke
YOLO_OFFLINE=true YOLO_CONFIG_DIR="$(mktemp -d)" python -m unittest discover -s tests -v
```

Run commands at the package root. The entry point imports the bundled Ultralytics 8.3.163 fork, not a pip-installed substitute. The package contains the original model/parser source and retains the upstream license. No dataset images, trained weights, or third-party detector runs are distributed.

## Prepare data

**VisDrone2019-DET.** Download the official train and val archives from the [dataset project](https://github.com/VisDrone/VisDrone-Dataset). After extracting them into one parent, run:

```sh
python prepare_visdrone.py --source /path/to/extracted/VisDrone --output outputs/visdrone-data
```

This creates the YOLO labels and the experiment's category-ID-1-to-10 validation COCO JSON. Existing prepared data can use `configs/visdrone.example.yaml`.

**CARPK.** Start from the historical YOLO export: 989/459 images in `images/{train,val}` with matching `labels/{train,val}`, plus its validation COCO JSON. The script does not download the dataset, convert raw official annotations, or create a new split. It links images, copies labels, and normalizes the COCO IDs without changing bounding boxes, areas, or `category_id: 0` (car). The script also accepts the already ID-fixed COCO file. Keep the source images available after running it.

```sh
python prepare_carpk.py --source /path/to/CARPK-YOLO --gt /path/to/CARPK_val.json --output outputs/carpk-data
```

For an equivalent prepared dataset, you can also adapt `configs/carpk.example.yaml` to point at its positive-ID COCO file. The 459-image `val` is used for both checkpoint selection and reporting, not as a second independent holdout.

**VEDAI.** Extract the RGB 512 vehicle files and the matching annotations into `Vehicules512/` and `Annotations512/` below the same parent. The preparation entry point links RGB files, converts quadrilaterals to enclosing HBBs and applies the bundled seed-42 split membership (996/124/126) and eight-class mapping. This is not the original oriented-box or ten-fold protocol.

```sh
python prepare_vedai.py --raw /path/to/extracted/VEDAI --output outputs/vedai-data
```

## Train and report

```sh
python reproduce.py train --dataset visdrone --data outputs/visdrone-data/visdrone.yaml --device 0 --work-dir outputs/visdrone-train
python reproduce.py train --dataset carpk --data outputs/carpk-data/carpk.yaml --device 0 --work-dir outputs/carpk-train
python reproduce.py train --dataset vedai --data outputs/vedai-data/data.yaml --device 0 --work-dir outputs/vedai-train
python reproduce.py eval --dataset visdrone --data outputs/visdrone-data/visdrone.yaml --weights outputs/visdrone-train/train/weights/best.pt --device 0 --work-dir outputs/visdrone-eval
python reproduce.py eval --dataset carpk --data outputs/carpk-data/carpk.yaml --weights outputs/carpk-train/train/weights/best.pt --device 0 --work-dir outputs/carpk-eval
python reproduce.py eval --dataset vedai --data outputs/vedai-data/data.yaml --weights outputs/vedai-train/train/weights/best.pt --device 0 --work-dir outputs/vedai-test
```

The default training variant is `full`. To train a VisDrone ablation/transfer graph, pass `--variant` from `reproduce.py list`; to evaluate it, pass its own checkpoint using `--weights`. The examples use one GPU; use `--device cpu` for a small diagnostic run, not a timing comparison. The work directory must not exist yet. Evaluate only trusted local `.pt` files: legacy PyTorch model archives can contain pickled objects.

Use `coco_metrics.json` (fractions), not the native console's mAP, for reported COCO metrics. VisDrone and CARPK evaluation use native rectangular validation, B8, and rounded COCO boxes/scores. VEDAI uses the historical B4 list predictor on the 512×512 test images resized to 640² and writes raw FP32-derived boxes/scores. All retain detections after NMS at confidence 0.001, IoU 0.7 and at most 300 per image; this export limit does not change the distinct COCO scoring caps. For scoring existing JSON without inference, use `python reproduce.py score --gt GT.json --predictions PRED.json --eval-max-det 100` (or `300` for CARPK/VEDAI).
