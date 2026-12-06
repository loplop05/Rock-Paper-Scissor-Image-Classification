# RPS Vision Lab

Local showcase page for the Rock-Paper-Scissors CNN project.

## Run

From the project root:

```powershell
rtk proxy python web/app.py
```

Open <http://127.0.0.1:5000>.

The dark showcase reads the verified PyTorch checkpoint and Phase 3 CSV results directly from the repository. It includes official dataset sample images, game rules, model details, an inference code sample, report links, animated scroll reveals, and a live upload demo.

The upload demo applies the same resize and tensor preprocessing as the notebook, then returns the predicted class, confidence, and class probabilities. Sample-image attribution is documented in `static/samples/README.md`.
