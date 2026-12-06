# RPS Vision Lab

Local showcase page for the Rock-Paper-Scissors CNN project.

## Run

From the project root:

```powershell
rtk proxy python web/app.py
```

Open <http://127.0.0.1:5000>.

The page reads the verified PyTorch checkpoint and Phase 3 CSV results directly from the repository. The upload demo applies the same resize and tensor preprocessing as the notebook, then returns the predicted class, confidence, and class probabilities.
