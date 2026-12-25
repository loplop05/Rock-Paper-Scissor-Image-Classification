# Live demo plan: 3-5 minutes

This is a script, not evidence of a completed presentation or recording.

- 0:00-0:40: Explain Track A, three classes, 600 synthetic images and 420/90/90 split. Show unchanged Phase 1 proposal.
- 0:40-1:30: Open the manifest and contact sheet. Explain RGB, resize 64x64, [0,1], filename sequence grouping and its limits.
- 1:30-2:20: Show the two-block Phase 2 model, SGD/Adam validation comparison and saved best epoch. Explain why final-epoch weights can be worse.
- 2:20-3:15: Show fixed Phase 3 candidates, loss curves, selected model and confusion matrix. Read real metrics including poor Scissors recall. Disclose previous test exposure and local execution.
- 3:15-4:15: Start `python web/app.py`; upload a genuinely new hand photograph. Show prediction probabilities; explain uncalibrated confidence and synthetic/real domain shift. Do not promise a correct prediction.
- 4:15-4:45: Explain unmet reliability target, inherited labels, limited independent sequences, pending Colab check and future independent evaluation.
