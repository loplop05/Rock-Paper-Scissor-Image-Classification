# Rock Paper Scissors - 600-image dataset

Source: [Laurence Moroney (2019)](https://laurencemoroney.com/datasets.html), [TensorFlow Datasets catalog](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Images are CGI RGB hands on white backgrounds.

Official archives: [training](https://storage.googleapis.com/download.tensorflow.org/data/rps.zip), [test](https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip).
The notebook downloads these archives and the fixed [split manifest](split_manifest.csv) automatically (no manual uploads). Images remain unchanged.

| Split | Paper | Rock | Scissors | Total |
|---|---:|---:|---:|---:|
| train | 140 | 140 | 140 | 420 |
| val | 30 | 30 | 30 | 90 |
| test | 30 | 30 | 30 | 90 |

Phase 1's source, classes, counts and 64x64 RGB preprocessing are unchanged. The existing training and validation filenames are retained. The new test selection uses seed 42 and excludes the previous 90 test filenames and identical bytes. It was fixed before evaluating the selected model. Prior results were not used to select the final model. The prior test selection remains available in Git history. Filename groups stay in one split; exact RGB duplicates and heuristic visual near-copies were checked after the final evaluation. Underlying CGI asset independence is not guaranteed.

Phase 2 evaluates validation only. Phase 3 selects the best validation checkpoint, then evaluates only that model on the new test set. The final model's saved CPU-run metrics are 90% validation and 84.44% test, with 66.67% test Scissors recall. No tuning after test.

A separate ZIP with the exact 600 split files is available to the student for uploading to a shared Google Drive folder, Kaggle or Roboflow as required by the instructor. That sharing-platform link is still pending student upload. The official archives and manifest are public and reproducible. Local image folders and checkpoints are not committed to Git.
