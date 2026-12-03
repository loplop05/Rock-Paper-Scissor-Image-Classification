# Rock-Paper-Scissors Image Classification Using CNN

Computer Vision (0135326) project for Al-Zaytoonah University of Jordan.

## Project status

- Phase 1 proposal: present in `docs/Phase1_Proposal.pdf`.
- Current phase: Phase 2 preparation.
- Training and evaluation: not started.
- Verified model results: none yet.
- Colab notebook: not created yet.

## Project goal

Build a simple CNN from scratch that classifies one hand gesture image as Rock, Paper, or Scissors. The complete pipeline will run in Google Colab and will include dataset loading, visualization, classical preprocessing, training, loss curves, and later evaluation on unseen test data.

## Approved configuration

| Item | Decision |
| --- | --- |
| Track | Track A - image classification |
| Classes | Rock, Paper, Scissors |
| Dataset target | 600 labelled images, 200 per class |
| Planned split | 420 train, 90 validation, 90 test |
| Image format | 64 x 64 RGB |
| Preprocessing | Resize and normalize pixel values to [0, 1] |
| Model | Simple CNN built from scratch |
| Framework | TensorFlow and Keras |
| Environment | Google Colab |
| Random seed | 42 |

## Proposed repository structure

```text
AGENTS.md
README.md
.gitignore
docs/
  CV_0135326_Project_Requirements.pdf
  Phase1_Proposal.pdf
  Phase2_Progress_Report.pdf
notebooks/
  RPS_Phase2_Colab.ipynb
dataset/
  README.md
results/
  loss_curves.png
  rps_baseline.keras
```

Only files that exist and have verified contents should be marked complete. The dataset itself will not be committed until its license permits redistribution and the user approves it.

## Dataset note

The Phase 1 proposal names Laurence Moroney's Rock Paper Scissors Dataset, available through TensorFlow Datasets, and records CC BY 2.0. This source and license still need to be verified and approved before implementation.

## Google Colab workflow

After the notebook is created, it can be opened from GitHub or cloned inside Colab:

```python
!git clone https://github.com/loplop05/Rock-Paper-Scissor-Image-Classification.git
%cd Rock-Paper-Scissor-Image-Classification
```

The notebook will be developed and tested cell by cell. Verified notebook changes can then be saved back to GitHub using the approved GitHub workflow. No training result is reported until the notebook is actually executed and checked.

## Future deliverables

- Labelled dataset or an approved dataset link with its split.
- Complete Google Colab notebook.
- One-page Phase 2 progress report PDF.
- Trained baseline model and actual loss curves.

Phase 3 deliverables are intentionally deferred until explicit authorization.
