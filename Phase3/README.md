# Phase 3 Technical Deliverables

This folder contains the executed PyTorch Phase 3 pipeline for the Rock-Paper-Scissors image classification project.

## Main files

- `RPS_Phase3_Final_Colab.ipynb`: executable Google Colab notebook.
- `RPS_Final_Model.pt`: selected PyTorch checkpoint.
- `Results_Summary.md`: verified implementation and evaluation summary.
- `Evaluation_Results.csv`: test loss, accuracy, precision, recall, and counts.
- `Training_History.csv`: baseline and improved training histories.
- `Test_Predictions.csv`: one row per test image.
- `Confusion_Matrix.csv`: final confusion matrix values.
- `Error_Analysis.md`: displayed errors, confidence, causes, and limitations.
- `Model_Architecture.txt`: final PyTorch architecture.
- `Project_Requirements_Checklist.md`: requirement status.
- `figures/`: generated PNG figures.

## Verified run

- Dataset: 600 images, balanced across paper, rock, and scissors.
- Split: 420 train, 90 validation, 90 test.
- Final model: improved CNN selected using validation accuracy.
- Test accuracy: 0.7444.
- Correct predictions: 67.
- Incorrect predictions: 23.

The earlier requested `.keras` filename was adapted to `.pt` because this project was explicitly converted to PyTorch. The checkpoint is loaded with `torch.load` and is not a Keras model.

## Run in Colab

Open `RPS_Phase3_Final_Colab.ipynb` in Google Colab and run all cells from top to bottom. The notebook downloads the official archives, rebuilds the deterministic split, trains both candidates, selects by validation accuracy, evaluates the untouched test set, and provides an upload-based demo.

Runtime data is created outside this folder in `phase3_runtime_data/` and is intentionally not committed.
