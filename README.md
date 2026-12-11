# Fairness-Aware Spatiotemporal Mixture-of-Experts with Selective LoRA Test-Time Adaptation for Multimodal Brain Age Estimation

This repository contains the implementation of **Fair-STMoE**, a fairness-aware multimodal brain-age estimation framework, together with a participant-specific **selective Low-Rank Test-Time Adaptation (LoRA-TTA)** strategy.

The framework combines structural MRI and functional MRI representations, supports samples with different modality availability, incorporates sex-aware training objectives, and adapts a small set of modality-specific low-rank parameters for eligible target participants.

## Method overview

- **Structural representation:** a 3D ConvNeXt encoder learns anatomical features from T1-weighted MRI.
- **Functional representation:** a temporal Transformer models ordered resting-state fMRI observations.
- **Modality-aware expert routing:** a Mixture-of-Experts (MoE) module combines structural-only, functional-only, or paired structural and functional predictions according to modality availability.
- **Fairness-aware optimization:** demographic-balanced participant sampling and a sex-wise prediction-error regularizer are included in multimodal training.
- **Selective LoRA-TTA:** participant-level stochastic consistency checks and chronological-age-guided eligibility screening determine whether modality-specific low-rank adapters are optimized. The remaining model parameters stay frozen.

## Framework figures

The following three figures show the overall architecture, the source-model training procedure, and participant-specific test-time adaptation.

<p align="center">
  <img src="figures/figure_01.png" alt="Figure 1. Overall Fair-STMoE architecture" width="100%">
</p>
<p align="center"><em>Figure 1. Overall Fair-STMoE architecture, including structural pretraining, multimodal representation learning, fairness-aware expert routing, and selective low-rank test-time adaptation.</em></p>

<p align="center">
  <img src="figures/figure_02.png" alt="Figure 2. Two-stage Fair-STMoE training strategy" width="100%">
</p>
<p align="center"><em>Figure 2. Two-stage training strategy: structural encoder pretraining followed by multimodal spatiotemporal learning and fairness-regularized optimization.</em></p>

<p align="center">
  <img src="figures/figure_03.png" alt="Figure 3. Participant-specific selective LoRA-TTA" width="100%">
</p>
<p align="center"><em>Figure 3. Participant-specific selective LoRA-TTA with stochastic prediction consistency, age-guided eligibility, modality-specific low-rank projections, and feature-preserving optimization.</em></p>

> **Figure file paths:** the README expects the three image files to be named `figure_1.png`, `figure_2.png`, and `figure_3.png` inside the repository's existing `figures/` directory. GitHub paths are case-sensitive; rename the existing images or adjust the paths above to match their exact filenames.

## Repository structure

```text
brain-tta/
├── figures/
│   ├── figure_1.png
│   ├── figure_2.png
│   └── figure_3.png
├── 01_preprocessing.py
├── 02_training.py
├── 03_test_time_adaptation.py
├── 04_evaluation.py
├── README.md
└── requirements.txt
```

The `figures/` directory is part of the repository. The other directories described below are working directories created in Google Drive during data preparation, training, adaptation, and evaluation; they are not repository subdirectories.

## Datasets

The experiments use four publicly available neuroimaging cohorts:

| Dataset | Modalities used | Role in the framework |
|---|---|---|
| IXI | Structural MRI | Structural encoder pretraining |
| Dallas Lifespan | Structural MRI and resting-state fMRI | Multimodal training and fairness-aware expert learning |
| PEARL-Neuro | Functional MRI | Functional-only participant-specific adaptation |
| Parkinson's disease cohort | Structural MRI and functional MRI | Multimodal participant-specific adaptation |

The preprocessing code refers to the following OpenNeuro dataset identifiers:

- Dallas Lifespan: `ds004856`
- PEARL-Neuro: `ds004796`
- Parkinson's disease cohort: `ds005892`

IXI is handled separately by the preprocessing workflow. Dataset files are not included in this repository. Obtain each dataset from its official source and follow its access and data-use conditions.

## Environment

The scripts are written for a **Google Colab** workflow with Google Drive mounted at `/content/drive`. They import `google.colab.drive` and use Drive-based paths, so they are not configured as standalone local-machine scripts without path and Drive-mount changes.

A CUDA-capable GPU is recommended for model training and test-time adaptation. The paper's experiments used GPU-accelerated PyTorch in Google Colab.

### Install dependencies

In a Colab notebook, clone the repository and install the dependencies:

```bash
!git clone https://github.com/machinelearning377-coder/brain-tta.git
%cd /content/brain-tta
%pip install -r requirements.txt
```

Colab supplies the `google.colab` runtime module. PyTorch should be installed with a build compatible with the runtime's CUDA configuration; use Colab's preinstalled build or the appropriate PyTorch installation command for a different environment.

## Data and working-directory layout

The scripts use the following Google Drive root:

```text
/content/drive/MyDrive/Brain_Age_Research/
├── Datasets/
│   ├── IXI/
│   ├── Dallas_Lifespan/
│   ├── PEARL_Neuro/
│   └── Parkinsons/
├── Dataset_Audit_Fast/
├── Verified_Metadata/
├── Cleaned_Metadata/
├── Preprocessed_Training/
│   └── Splits/
│       └── Participant_Splits.csv
├── Model_Training/
│   ├── Development_Session_Manifest.csv
│   ├── Development_Input_Manifest.csv
│   └── Fair_STMoE_Training/
│       ├── Complete_Training_Status.json
│       ├── Stage_1_IXI/
│       └── Stage_2_Dallas_Lifespan/
│           └── Best_Model.pt
├── External_Evaluation/
│   └── Selective_TTA_Inputs/
│       ├── External_Input_Manifest.csv
│       ├── External_Metadata.csv
│       └── External_Input_Cache/
└── Visualizations/
```

These are the working paths referenced by the scripts. The preprocessing and training steps create or consume the corresponding files. In particular, the test-time adaptation script expects the trained Stage 2 checkpoint, participant split and development manifests, and the prepared external-input manifest, metadata, and `.npz` cache to be present at the locations shown above.

The cached inputs used by adaptation are expected to contain:

- `T1`: structural input with shape `(1, 96, 96, 96)` when structural MRI is available.
- `fMRI`: functional input with shape `(128, 1, 32, 32, 32)`.
- `Mask`: modality-availability indicator.

Do not upload raw participant MRI data, demographic files, model checkpoints, or generated caches to the public repository. Keep them in the appropriate private or access-controlled storage location.

## Running the pipeline

Run the scripts in the following order from the repository directory in Google Colab. Each script contains its own Google Drive mount operation.

### 1. Dataset preprocessing and metadata preparation

```python
%run 01_preprocessing.py
```

This script handles dataset acquisition options, scan auditing, participant and modality metadata checks, and metadata preparation. Review the dataset download flags and paths near the top of the relevant code section before starting large downloads.

### 2. Fair-STMoE model training

```python
%run 02_training.py
```

This stage performs structural pretraining on IXI and multimodal Fair-STMoE training on Dallas Lifespan. The resulting source checkpoint is expected at:

```text
Brain_Age_Research/Model_Training/Fair_STMoE_Training/Stage_2_Dallas_Lifespan/Best_Model.pt
```

### 3. Selective low-rank test-time adaptation

Before running this step, ensure that the external evaluation manifests and `.npz` inputs described in the **Data and working-directory layout** section are prepared and available.

```python
%run 03_test_time_adaptation.py
```

The script loads the Stage 2 source checkpoint and the external evaluation cache. It writes timestamped adaptation results, publication graphs, and participant-specific adapter outputs under:

```text
Brain_Age_Research/External_Evaluation/Leakage_Free_Label_Guided_LoRA_TTA/
```

### 4. Evaluation and visualizations

```python
%run 04_evaluation.py
```

This stage computes validation metrics and generates publication-oriented visualizations from the saved training outputs. The generated figures are written under the `Visualizations/` directory in the Google Drive project root.

## Key model configuration

The main configuration described in the paper includes:

| Component | Setting |
|---|---|
| Structural input | `1 × 96 × 96 × 96` |
| Functional input | `128 × 1 × 32 × 32 × 32` |
| Structural pretraining | Up to 40 epochs; batch size 8; AdamW; learning rate `3e-4` |
| Multimodal training | Up to 50 epochs; batch size 4; AdamW |
| Modality dropout | `0.30` |
| Fairness loss coefficient | `0.10` |
| Auxiliary loss coefficient | `0.25` |
| LoRA rank and scaling | Rank `8`; scaling `16` |
| Stochastic adaptation passes | `50` |
| Adaptation optimization | `20` iterations; AdamW; learning rate `1e-4` |

## Notes

- The data split is participant-level; repeated sessions from the same participant must remain in the same partition.
- The selective adaptation procedure is chronological-age-guided. It is not fully label-free test-time adaptation because chronological age is used for eligibility screening.
- The scripts rely on the expected Google Drive directory structure. If the project is moved to another location, update the `ROOT` paths in the scripts consistently.
- This code is intended for research and reproducibility. It is not a clinical diagnostic system.
