# Project Requirements Checklist

Source: `CV_0135326_Project_Requirements.pdf` from the Computer Vision course.

| Requirement | Status | Evidence |
| --- | --- | --- |
| Track A image classification | Complete | Three-class PyTorch CNN |
| At least 3 classes | Complete | Paper, rock, scissors |
| At least 200 labelled images | Complete | 600 images used |
| Train/validation/test split | Complete | 420 / 90 / 90 |
| Dataset source and licence | Complete | `dataset/README.md`, `Results_Summary.md` |
| Classical preprocessing | Complete | RGB conversion, resize to 64x64, tensor scaling to [0, 1] |
| Dataset loading and visualization | Complete | Notebook and `figures/` |
| CNN from scratch | Complete | `Model_Architecture.txt` |
| Training loop, optimizer, learning rate | Complete | Notebook and `Training_History.csv` |
| Baseline and justified improvement | Complete | Baseline vs augmentation + Dropout comparison |
| Validation-based model selection | Complete | `validation_comparison.csv` |
| Unseen test evaluation | Complete | `Evaluation_Results.csv` |
| Accuracy | Complete | Test accuracy: 0.7444 |
| Per-class precision and recall | Complete | `Evaluation_Results.csv` |
| Confusion matrix | Complete | `Confusion_Matrix.csv` and figure |
| Error analysis | Complete | `Error_Analysis.md` and incorrect examples figure |
| New-image demo | Complete | Upload cell in final notebook |
| End-to-end Google Colab notebook | Complete | `RPS_Phase3_Final_Colab.ipynb` |
| Final model | Complete | `RPS_Final_Model.pt` |
| 4-6 page report | Deferred | Explicitly outside this technical implementation task |
| 3-5 minute demo recording | Deferred | Requires a separate recording step |

## Framework note

The original supporting-file example used `RPS_Final_Model.keras`, but the project was explicitly converted to PyTorch. The technically correct equivalent is `RPS_Final_Model.pt`.
