# Rock-Paper-Scissors Image Classification

Computer Vision 0135326, Al-Zaytoonah University of Jordan. CNN from scratch, PyTorch; Phase 1 unchanged.

**Reliability target not met.** This is an experimental academic classifier; Scissors failure remains.

| Model | Optimizer / LR | Best / run epochs | Val accuracy | Macro F1 | Recall P/R/S |
|---|---|---|---|---|---|
| adam_baseline | Adam / 0.001 | 14 / 22 | 62.22% | 0.5055 | 86.67%/100.00%/0.00% |
| sgd_baseline | SGD / 0.01 | 12 / 20 | 52.22% | 0.4357 | 80.00%/76.67%/0.00% |
| aug_dropout | Adam / 0.001 | 21 / 29 | 52.22% | 0.4993 | 13.33%/73.33%/70.00% |
| aug_dropout_bn | Adam / 0.001 | 5 / 13 | 58.89% | 0.4955 | 100.00%/76.67%/0.00% |
| aug_dropout_bn_conv3 | Adam / 0.001 | 17 / 25 | 66.67% | 0.5473 | 100.00%/100.00%/0.00% |

Final test accuracy **55.56%**, macro F1 **0.4657**.

Historical test results (67/90) were already known. The revised subset is not claimed completely untouched. No current model was selected using test results, and no experiment followed the final test evaluation. Filename groups prevent related named sequences crossing splits; subject/asset independence and all near-duplicates cannot be guaranteed. Only one validation sequence per class and 90 test images limit confidence. Synthetic-to-real generalization remains unmeasured.

## Run

1. Open `notebooks/RPS_Phase2_Colab.ipynb` in Colab; upload this revised repository and run cells top to bottom.
2. Run `Phase3/RPS_Phase3_Final_Colab.ipynb`, reusing Phase 2 artifacts. The final test follows a saved selection lock. Do not tune after seeing it.
3. For local reproduction: `python tools/improve_project.py`. This retrains the fixed plan and stores actual notebook outputs.
4. Rebuild documentation: `python tools/build_deliverables.py`; verify: `python tools/verify_project.py`.
5. Local demo: `python web/app.py`, then http://127.0.0.1:5000. Confidence is uncalibrated softmax.

The official archives download only if missing. Internet access is needed on first run. Colab normally provides training dependencies. Install `requirements.txt` for local execution; exact executed package versions are recorded in `Phase3/runtime.json`. Saved outputs were executed on local CPU, not verified in Colab. Revised files have not been pushed.

## Evidence and deliverables

- `dataset/split_manifest.csv`: exact 600 source paths, labels, split, sequence IDs and hashes.
- `dataset/audit.json`, `near_duplicate_review.json`: counts and leakage checks; no independence guarantee.
- `dataset/legacy_metrics.json`: previous checkpoint validation and historical comparison. Original local artifacts: `tmp/before_improvement/` (ignored).
- `notebooks/results/`: Phase 2 checkpoint, experiments, validation metrics and figures.
- `Phase3/`: final checkpoint, five-candidate comparison (two Phase 2 + three Phase 3), test predictions, per-class metrics, errors, figures and selection lock.
- `docs/Phase2_Progress_Report.pdf`: one page. `docs/RPS_Final_Report_Ammar.pdf`: five pages.
- `docs/Teaching_Guide_AR.md`: Jordanian Arabic code walkthrough; `docs/Demo_Script.md`: 3-5 minute live demo plan, not a recording.
- `RPS_Phase3_Complete.zip`: current notebooks, results, reports, manifest and demo code; source images excluded.

Laurence Moroney (2019), Rock Paper Scissors, official TensorFlow archives. The existing project records CC BY 2.0, source checked on 2026-12-03. The TensorFlow catalog was retrieved during this revision; the creator's current licence page could not be retrieved. Current independent licence reconfirmation remains pending. No new dataset images are committed. Changes: balanced subset selection, RGB conversion, resizing, normalization, training-only augmentation.

Sources: [TensorFlow catalog](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors), [creator](https://laurencemoroney.com/datasets.html), [licence reference](https://creativecommons.org/licenses/by/2.0/).
