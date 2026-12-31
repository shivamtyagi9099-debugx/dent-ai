# Dent-AI

How much accuracy does a larger image classifier buy? I trained MobileNetV2 and ResNet50 to distinguish six categories of oral photographs and compared their size, latency and macro F1. A Streamlit dashboard displays predictions and Grad-CAM heatmaps.

| Model | Macro F1 | Balanced accuracy | Latency | Size |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV2 | 0.9542 | 95.36% | 4.64 ms | 8.7 MB |
| ResNet50 | 0.9575 | 95.90% | 5.91 ms | 90.0 MB |

In the [recorded experiment](model_comparison_results.csv), ResNet50 gained 0.0033 macro F1. MobileNetV2 used about one tenth of the storage. Timing depends on the hardware. The two models’ reported confidence intervals overlap.

This is a classroom experiment. The scores describe this dataset only. The app assumes every image belongs to one of six categories and has no healthy control class. Do not use the output for diagnosis, treatment or triage.

## Reproduce the workflow

Use Python 3.11 and a dataset you have permission to use. The repository excludes training photographs and model weights. Place images in matching class folders under `data/train/` and `data/val/`. Preserve the spelling and order of the labels below so the dashboard matches the training indices.

```text
Calculus   Caries   Gingivitis   Mouth Ulcer   Tooth Discoloration   hypodontia
```

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python data_audit.py
python main.py
python evaluate.py
streamlit run app.py
```

Training downloads pretrained torchvision weights. The dashboard needs at least one local checkpoint, either `mobilenetv2_best.pth` or `resnet50_best.pth`. Evaluation writes a fresh comparison CSV. Keep a copy of the original results if you want to compare runs.
