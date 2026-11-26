# Fruit Inspector (FCVG101 coursework)

Visual-inspection assistant: classical CV engine (Task 1), CNN freshness classifier (Task 2), chat-style web app (Task 3).

## Setup
    pip install -r requirements.txt
Dataset: https://github.com/zijianchen98/Fruit-freshness-detection-dataset (download and unzip).

## Trained model
Download `fruitnet.pt` from https://drive.google.com/file/d/16O7Z3wV2KEQObZaK8FfHAx3JzlTEzw3E/view?usp=sharing and place it at `models/fruitnet.pt` (create the `models` folder). The app needs it for classification.

## Reproduce
    python -m dl.data_pipeline <dataset_dir> outputs/cache      # ingest, clean, crop, split, cache
    python scripts/run_task1.py --data <dataset_dir>            # calibration / filtering / features / measure figures
    python -m dl.train --epochs 22                              # trains FruitNet -> models/fruitnet.pt (~20 min on 1 CPU core)
    python -m dl.evaluate --data <dataset_dir>                  # test metrics, confusion matrix, Grad-CAM
    python scripts/build_report.py                              # PDF report
    python app.py                                               # web app at http://127.0.0.1:7860

## Layout
- `cv_engine/` calibration, filtering, features, measure (Task 1)
- `dl/` data pipeline, augmentation, model, training, evaluation, Grad-CAM (Task 2)
- `inspector.py` intent router + tools; `app.py` Gradio UI (Task 3)
