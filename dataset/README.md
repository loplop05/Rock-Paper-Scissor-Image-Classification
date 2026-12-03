# Dataset Documentation

## Proposed source

Laurence Moroney's **Rock Paper Scissors Dataset**, available through the official TensorFlow Datasets catalog:

- Dataset catalog: https://www.tensorflow.org/datasets/catalog/rock_paper_scissors
- Creator's dataset page: https://laurencemoroney.com/datasets.html
- Official training archive: https://storage.googleapis.com/download.tensorflow.org/data/rps.zip
- Official test archive: https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip
- Dataset citation: Laurence Moroney, *Rock, Paper, Scissors Dataset*, 2019.

The TensorFlow Datasets catalog currently documents:

- 2,520 examples in the `train` split.
- 372 examples in the `test` split.
- Three labels: Rock, Paper, and Scissors.
- 300 x 300 RGB images stored as uint8 values.

The creator's page describes the images as CGI-generated hand gestures on plain white backgrounds and states that the dataset is licensed under **Creative Commons Attribution 2.0 (CC BY 2.0)**.

## Required attribution

When using or redistributing the dataset, credit Laurence Moroney, link to the dataset source and the CC BY 2.0 license, and state any changes made. The license permits sharing and adaptation subject to its attribution and notice requirements.

Suggested attribution:

> Rock Paper Scissors Dataset by Laurence Moroney (2019), used under Creative Commons Attribution 2.0.

## Project subset and split

This project plans to use a balanced subset of **600 labelled images**:

| Class | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Rock | 140 | 30 | 30 | 200 |
| Paper | 140 | 30 | 30 | 200 |
| Scissors | 140 | 30 | 30 | 200 |
| **Total** | **420** | **90** | **90** | **600** |

The split is based on the approved Phase 1 proposal. The notebook must implement and record the exact deterministic selection procedure before any model training. The test images must remain unseen during training and model selection.

## Current status

- Source and license pages verified on 2026-12-03.
- The 600-image subset has not yet been downloaded or selected in this repository.
- Duplicate detection and data-leakage checks have not yet been run.
- No dataset files are committed yet. Large local dataset files remain ignored by `.gitignore` until redistribution is approved.

## Reproducibility requirements

The Phase 2 notebook must record:

1. The dataset version or download source.
2. The random seed (`42`).
3. The class counts before and after selection.
4. The exact train/validation/test file lists or a reproducible way to regenerate them.
5. The duplicate and leakage checks.
6. A small visualization showing examples from each class and split.
