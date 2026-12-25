# Dataset and reproducible split

Laurence Moroney (2019), Rock Paper Scissors, official TensorFlow archives. The existing project records CC BY 2.0, source checked on 2026-12-03. The TensorFlow catalog was retrieved during this revision; the creator's current licence page could not be retrieved. Current independent licence reconfirmation remains pending. No new dataset images are committed. Changes: balanced subset selection, RGB conversion, resizing, normalization, training-only augmentation.

Source links: https://www.tensorflow.org/datasets/catalog/rock_paper_scissors, https://laurencemoroney.com/datasets.html, https://creativecommons.org/licenses/by/2.0/. Download: https://storage.googleapis.com/download.tensorflow.org/data/rps.zip and https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip. Catalog counts: 2,520 official train and 372 official test; 300x300 RGB source images.

600 selected images: each class has 140 training, 30 validation, 30 test. Training/validation originate in the official training archive; test originates in the official test archive, as Phase 1 specifies.

Algorithm (seed 42): group filename stems before their final dash; reserve every official test sequence name; remove matching sequence names from training candidates (notably testscissors01/02/03); shuffle remaining group names; reserve the first entire sequence for validation, sample 140 from remaining sequences, sample 30 from validation sequence and 30 from official test. Sort inputs before seeded shuffling. Persist relative source paths, class mapping, sequences, file SHA256, decoded RGB and resized-pixel SHA256. Existing manifest must equal regenerated selection, or execution stops.

No duplicate file, decoded RGB, or 64x64 resized RGB among the 600. Zero shared sequence IDs between any splits. Nearest cross-split 32x32 RGB MAE review found no pairs below the fixed 0.005 flag; this is a heuristic, not proof of no visual near-duplicates. Sequence IDs do not guarantee different people/assets. Only three validation sequences total; uncertainty remains. Labels are inherited from official class folders and mapped paper=0, rock=1, scissors=2. Training contact sheet reviewed for representative label plausibility, not every image relabelled.

The notebook downloads and regenerates the subset from the manifest procedure. Images remain ignored; no dataset redistribution is added. Phase 2 reads test pixels only for integrity auditing, never test predictions or model selection.
