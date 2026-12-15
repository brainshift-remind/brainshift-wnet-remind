# Resection Aware and Uncertainty Aware Brain Shift Prediction on ReMIND

Reproducing and extending **W-Net** for neurosurgical brain shift prediction on the public **ReMIND** dataset.

**Authors:** Syeda Misbah, Urooj Fatima
Department of Data Science and Artificial Intelligence, FAST National University of Computer and Emerging Sciences, Karachi, Pakistan

**Base paper:** T. Shimamoto, Y. Sano, K. Yoshimitsu, K. Masamune, and Y. Muragaki, "Precise Brain-shift Prediction by New Combination of W-Net Deep Learning for Neurosurgical Navigation," *Neurologia medico-chirurgica*, vol. 63, pp. 295 to 303, 2023. doi: 10.2176/jns-nmc.2022-0350

## Overview

During brain tumor surgery, the brain moves after the skull and dura are opened (brain shift), so navigation based on the preoperative MRI becomes inaccurate. W-Net, two connected 3D U-Nets, predicts the voxel wise 3D displacement field from the preoperative MRI alone and produces an updated MRI that compensates for brain shift.

The original study used private data. This project:

1. **Reproduces** the full W-Net pipeline on 99 patients from the public ReMIND dataset with the original evaluation protocol.
2. **Extension 1, resection and ventricle aware W-Net:** expected resection cavity and ventricle masks as extra inputs, loss restricted to brain tissue outside the cavity, plus a smoothness term.
3. **Extension 2, synthetic brain shift pretraining:** anatomy based synthetic shift fields and left right mirrored patients for pretraining, then fine tuning on real data.
4. **Extension 3, uncertainty maps:** Monte Carlo dropout gives a voxel wise uncertainty of the predicted displacement.

![Pipeline](figures/Fig1_pipeline.png)

## Repository structure

```
notebooks/
  01_preprocessing_colab.ipynb          Download ReMIND, preprocessing, ground truth fields (Google Colab)
  02_training_evaluation_kaggle.ipynb   Baseline W-Net, 5 fold CV, evaluation (Kaggle GPU)
  03_novelties_kaggle.ipynb             Extensions 1, 2, 3 and comparison with the baseline (Kaggle GPU)
figures/                                Figures used in the report
results/                                Result tables and figures of each run
report/                                 Final report (IEEE conference format)
requirements.txt
```

## How to run

**1. Preprocessing (Notebook 1, Google Colab, CPU is enough)**
1. Set `MAX_CASES = None` in the Config cell and run all cells.
2. One `.npz` file per patient is written to `MyDrive/remind_brainshift/processed/`. Finished patients are skipped if the session restarts.
3. The last cell creates `processed_for_kaggle.zip`.

**2. Baseline (Notebook 2, Kaggle)**
1. Upload `processed_for_kaggle.zip` to Kaggle as a private Dataset.
2. Create a notebook from this file, add the dataset as input, set Accelerator to GPU T4 and Internet to On.
3. Run with **Save Version > Save & Run All** and download `outputs_run_100_patients.zip` from the Output tab.

**3. Extensions (Notebook 3, Kaggle)**
1. Add the processed dataset and the output of Notebook 2 as inputs.
2. Set `NOVELTY` to `'N1'`, `'N2'` or `'N3'` and run **Save Version > Save & Run All** once per extension.
3. Each run reports the TRE tables, extra metrics and a paired comparison with the baseline.

## Results (99 patients, five fold cross validation)

**Reproduction**

| | Original study (248 patients) | This work (99 patients) |
|---|---|---|
| TC: pMR to uMR TRE (mm) | 4.14 to 2.31 | 6.73 to 6.07 |
| TC: Wilcoxon p | < 0.0001 | 0.010 |
| MSP: pMR to uMR TRE (mm) | 9.61 to 3.71 | 15.45 to 13.42 |
| MSP: Wilcoxon p | < 0.0001 | < 0.0001 |
| MSP: median POC | 65% | 9.5% |

**All models**

| | Baseline | Ext. 1 | Ext. 2 | Ext. 3 |
|---|---|---|---|---|
| TC uMR TRE (mm) | 6.07 | 5.85 | **5.78** | 6.10 |
| TC improved patients | 57 | 61 | **65** | 63 |
| TC median POC (%) | 9.1 | 10.4 | **15.6** | 9.3 |
| MSP uMR TRE (mm) | 13.42 | 13.14 | **12.98** | 13.41 |
| MSP improved patients | 71 | 78 | 78 | **80** |
| MSP median POC (%) | 9.5 | **13.1** | **13.1** | 10.8 |
| p vs. baseline (TC / MSP) | | 0.31 / 0.21 | 0.35 / 0.26 | 0.90 / 0.99 |

Extension 3 uncertainty was correlated with the prediction error (median voxel level Spearman 0.32; across patients at the tumor center 0.31, p = 0.002).

## Differences from the original study

| Item | Original | This work |
|---|---|---|
| Data | 248 patients, private | 99 patients, ReMIND (public) |
| Intraoperative MRI | After dural opening, before resection | After resection |
| Brain segmentation | SPM12 | HD-BET |
| Displacement field | MATLAB imregdemons | SimpleITK Demons, same default settings |
| Tumor mask | Thresholding with manual correction | Expert segmentation |
| Loss, optimizer, filters | Not reported | MSE, Adam, Gaussian filters |

Because the intraoperative MRI in ReMIND was acquired after resection, the tumor region is a resection cavity and the Demons ground truth is less reliable there. Results are therefore not directly comparable with the original study.

## Data

ReMIND: https://doi.org/10.7937/3RAG-D070 (The Cancer Imaging Archive, CC BY 4.0). P. Juvekar et al., *Scientific Data* 11, 494 (2024). Imaging data, processed files and trained models are not stored in this repository.

## Note

This is a research prototype for a course project. Updated images are predictions and must not be used for clinical decisions.
