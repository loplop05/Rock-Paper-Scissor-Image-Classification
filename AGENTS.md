# Rock-Paper-Scissors Image Classification

## Project scope

- Course: Computer Vision (0135326), Al-Zaytoonah University of Jordan.
- Project: Rock-Paper-Scissors image classification using a CNN.
- Work exclusively in this repository.
- Preserve existing files and working code.
- Do not create another repository.
- Do not force-push, delete branches, merge pull requests, or push directly to `main` without explicit user approval.
- Use small, descriptive Git commits after verified milestones.

## Source of truth

- `docs/CV_0135326_Project_Requirements.pdf` is the official instructor requirement document when present.
- `Phase1/Proposal.pdf` records the approved Phase 1 project choices (relocated without changing its contents).
- Do not invent dataset sources, licenses, metrics, training results, screenshots, or completion evidence.
- If a required source or file is missing, report it explicitly.

## Approved project configuration

- Track A: image classification.
- Classes: Rock, Paper, Scissors.
- Dataset target: 600 labelled images, balanced at 200 images per class.
- Planned split: 420 training, 90 validation, and 90 testing images.
- Input: 64 x 64 RGB images.
- Preprocessing: resizing and normalization to [0, 1].
- Model: simple CNN built from scratch with PyTorch.
- Execution environment: Google Colab.
- Random seed: 42.
- Training metric: accuracy.
- Framework: PyTorch.
- Hyperparameter tuning may compare optimizers, learning rates, batch sizes, epochs, and loss choices, but exact values and results must be recorded only after execution.
- Do not introduce pretrained models or transfer learning without explicit approval.

## Required project phases

### Phase 1 - Problem Definition and Planning

The proposal must state the problem, track, classes, data source and license, split, and evaluation metrics. Preserve the approved proposal unless the user explicitly asks for a revision.

### Phase 2 - Design and Implementation

This is the current phase. It must cover dataset sourcing and license verification, labelled data and split verification, duplicate/data-leakage checks, reproducible splitting, loading and visualization, classical preprocessing, a baseline CNN, compilation, training, loss curves, model saving, and submission preparation.

Required deliverables are the labelled dataset or an approved link, a complete Colab notebook, and a one-page progress report PDF.

### Phase 3 - Testing, Evaluation and Final Submission

Do not implement Phase 3 until the user explicitly authorizes it. It will require unseen-test evaluation, accuracy, per-class precision and recall, a confusion matrix, error analysis, limitations, improvements, a 4-6 page report, and a 3-5 minute demo.

## Teaching and implementation rules

- Explain objectives and decisions in Jordanian Arabic; keep technical terminology in English.
- Assume the user is a beginner.
- Build the notebook cell by cell and wait for confirmation before advancing to the next teaching step.
- Explain every added or modified line, important parameters, expected cell output, and likely instructor questions.
- Prefer the simplest correct implementation.
- Avoid unnecessary modules, abstractions, applications, APIs, Docker, and CI/CD.
- Keep the notebook runnable from beginning to end in Google Colab.
- Never use the test set for training or model selection.
- Clearly distinguish proposed settings from verified results.
- Never claim that training or evaluation succeeded unless it was executed and checked.

## Workflow for each task

1. Inspect the current repository state.
2. Identify the relevant instructor requirement.
3. Explain the objective in Jordanian Arabic.
4. Propose the simplest approved implementation.
5. Make only the approved changes.
6. Verify what can actually be tested.
7. Explain how to run the relevant notebook cell in Google Colab.
8. Report changed files, checks performed, and remaining issues.
9. Wait for the user's confirmation before continuing to the next teaching step.

## Git workflow

- Do not create any branch without the user's explicit permission.
- Remote: `https://github.com/loplop05/Rock-Paper-Scissor-Image-Classification.git`
- Default branch: `main`.
- Review `git status` before and after changes.
- Use descriptive commit messages.
- Ask for approval before committing or pushing when the user has not already authorized it.
- Never commit credentials, API keys, private academic information, or an unapproved large dataset.
