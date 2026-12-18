# LoRA-Adapted DINOv2–CNN Fusion for Pneumonia Detection

Course project for COCSE701, Netaji Subhas University of Technology.
Authors: Abhishek Shubham Tirkey, Dhruv Mohanty

This project continues our Computer Vision project. The original model (**v1**) joins a DINOv2 Vision Transformer with a small CNN to detect pneumonia in chest X-rays. This semester's version (**v2**) changes the architecture and the training, and adds a fuller evaluation.

The full report is in [paper/CV_PAPER_v2.pdf](paper/CV_PAPER_v2.pdf).

## What changed from v1 to v2

| Part | v1 (original) | v2 (this semester) |
|---|---|---|
| Contrast | none | CLAHE |
| DINOv2 | all weights fine-tuned | frozen, with LoRA adapters on the last 6 blocks |
| Fusion | two vectors concatenated | cross-attention between image regions, then a learned gate |
| EMA | saved checkpoint only | also a teacher that guides training |
| Trained weights | 22.7M | **0.91M** |

## Results

624 test X-rays from PneumoniaMNIST-224; 8 epochs unless noted.

| Model | Trained weights | Accuracy (%) | AUC | Sensitivity (%) | Specificity (%) |
|---|---|---|---|---|---|
| ResNet-50 (1 seed) | 23.5M | 96.63 | 0.9962 | 99.49 | 91.88 |
| DenseNet-121 (1 seed) | 7.0M | 96.79 | 0.9950 | 99.23 | 92.74 |
| v1 (3 seeds) | 22.7M | 97.06 ± 0.37 | 0.9937 | 98.55 | 94.59 |
| v1, 30 epochs (1 seed) | 22.7M | 96.96 | 0.9950 | 99.23 | 93.16 |
| **v2 (3 seeds)** | **0.91M** | 96.96 ± 0.16 | 0.9923 | 97.86 | 95.44 |

- v2 matches v1 with 25 times fewer trained weights. It is not more accurate (McNemar p = 1.0).
- In the ablation, only LoRA has a clear effect: accuracy drops to 95.35% without it.
- Deferring the 20% most uncertain X-rays raises v2 accuracy from 97.4% to 99.2% (seed 42).
- v1's original 95.83% was measured on different image files and a different training/validation split, so it should not be compared directly with this table.

## How to run

```bash
pip install -r requirements.txt
python run_experiments.py    # v1, v2 and the ablation
python baselines.py          # ResNet-50 and DenseNet-121
```

Results of finished runs are saved in `outputs_v2/` and `outputs_v1_30ep/`, so both commands show the saved logs and need neither the dataset nor a GPU.

**See the tables and figures:** open `cv_final_v2.ipynb`, go to the heading "Extension: DINOv2–CNN v2" and run the cells from there. The cells above it are the original Colab notebook. They need Colab and a Kaggle key, and their outputs are already shown.

**Train v2 from scratch:**

```bash
python dinov2_cnn_v2.py --variant full --seed 42 --out_dir my_run
```

The first run downloads the dataset (about 214 MB) and the DINOv2 weights. One run takes about 7 minutes on an RTX 3050 Laptop GPU with 4 GB of memory. Other variants are `v1`, `no_clahe`, `no_lora`, `no_cross` and `no_distill`.

## Files

| Path | Content |
|---|---|
| `cv_final_v2.ipynb` | original notebook, followed by the v2 extension with results |
| `dinov2_cnn_v2.py` | v1 and v2 models, training and evaluation |
| `run_experiments.py` | runs all v1, v2 and ablation experiments |
| `baselines.py` | ResNet-50 and DenseNet-121 |
| `v1_original/davit_optimal_B.py` | original training script from the CV project |
| `outputs_v2/`, `outputs_v1_30ep/` | saved logs, metrics and test predictions |
| `paper/` | report |

## Data

[PneumoniaMNIST-224](https://medmnist.com/) (MedMNIST v2), based on the paediatric chest X-ray dataset of Kermany et al. (2018). The original v1 runs used the [Kaggle release](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) of the same dataset.

This is a research prototype and not for clinical use.
