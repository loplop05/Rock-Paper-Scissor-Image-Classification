# Phase 2 progress

Executed locally on CPU. Selected adam_baseline at epoch 14. Validation accuracy 62.22%, macro F1 0.5055; Scissors recall remains zero. Test inference is absent from Phase 2.

600 images, balanced 140/30/30 per class. Seed 42; fixed sequence-isolated manifest; no exact file/RGB/resized duplicates. Resize 64x64 RGB, pixels [0,1], simple two-block CNN, SGD 0.01 vs Adam 0.001, batch 32, max 30 epochs. Saved checkpoint restores best validation macro F1 rather than final epoch.

Laurence Moroney (2019), Rock Paper Scissors, official TensorFlow archives. The existing project records CC BY 2.0, source checked on 2026-12-03. The TensorFlow catalog was retrieved during this revision; the creator's current licence page could not be retrieved. Current independent licence reconfirmation remains pending. No new dataset images are committed. Changes: balanced subset selection, RGB conversion, resizing, normalization, training-only augmentation.

Artifacts: RPS_Phase2_Colab.ipynb, selection.json, experiments/, training_examples.png, training_validation_curves.png, validation_confusion_matrix.png.
