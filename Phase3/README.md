# Phase 3 deliverables

# Verified revised results

Selected model: **aug_dropout_bn_conv3**. Validation-only selection: macro F1, then minimum recall, accuracy, loss. The rule rewards balanced performance but does not impose a minimum per-class recall; it selected a model with a class failure. This limitation is reported, not repaired by post-test tuning.

| Model | Optimizer / LR | Best / run epochs | Val accuracy | Macro F1 | Recall P/R/S |
|---|---|---|---|---|---|
| adam_baseline | Adam / 0.001 | 14 / 22 | 62.22% | 0.5055 | 86.67%/100.00%/0.00% |
| sgd_baseline | SGD / 0.01 | 12 / 20 | 52.22% | 0.4357 | 80.00%/76.67%/0.00% |
| aug_dropout | Adam / 0.001 | 21 / 29 | 52.22% | 0.4993 | 13.33%/73.33%/70.00% |
| aug_dropout_bn | Adam / 0.001 | 5 / 13 | 58.89% | 0.4955 | 100.00%/76.67%/0.00% |
| aug_dropout_bn_conv3 | Adam / 0.001 | 17 / 25 | 66.67% | 0.5473 | 100.00%/100.00%/0.00% |

Phase 2 to Phase 3 on the same split: accuracy 62.22% -> 66.67%; macro F1 0.5055 -> 0.5473. Chance accuracy is 33.33%; selected validation accuracy exceeds chance by 33.33 percentage points. This does not establish per-class reliability.

Final test: **55.56%**, 50/90 correct, loss 1.351408, macro F1 0.4657.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| paper | 45.10% | 76.67% | 0.5679 | 30 |
| rock | 68.42% | 86.67% | 0.7647 | 30 |
| scissors | 100.00% | 3.33% | 0.0645 | 30 |

Confusion matrix (actual rows, predicted columns; paper/rock/scissors): `[[23, 7, 0], [4, 26, 0], [24, 5, 1]]`.

**Performance acceptance failed:** 85% not reached; Scissors validation recall 0%, test recall 3.33%. Augmentation-only candidate recovered 70% validation Scissors recall at the cost of paper recall 13.33%, supporting class-dependent failure rather than a universal missing class index. No class mapping or train/validation preprocessing mismatch was found. Candidate transformations did not yield a reliable classifier.

Old saved Phase 2 checkpoint: validation accuracy 64.44%, Scissors recall 10%, despite history peak 88.89%. Old Phase 3: validation 86.67%, test 74.44%; old split shared 21 train/validation sequence prefixes. These old/new split results are not a controlled performance comparison.

Historical test results (67/90) were already known. The revised subset is not claimed completely untouched. No current model was selected using test results, and no experiment followed the final test evaluation. Filename groups prevent related named sequences crossing splits; subject/asset independence and all near-duplicates cannot be guaranteed. Only one validation sequence per class and 90 test images limit confidence. Synthetic-to-real generalization remains unmeasured.

Laurence Moroney (2019), Rock Paper Scissors, official TensorFlow archives. The existing project records CC BY 2.0, source checked on 2026-12-03. The TensorFlow catalog was retrieved during this revision; the creator's current licence page could not be retrieved. Current independent licence reconfirmation remains pending. No new dataset images are committed. Changes: balanced subset selection, RGB conversion, resizing, normalization, training-only augmentation.

Local CPU execution with saved notebook outputs; Colab execution and live/recorded demo remain to be performed. No commit, push, merge or Moodle submission was performed.

Run the final notebook after Phase 2, from top to bottom. All revised files must be uploaded to Colab until published; cloning the remote alone will retrieve the older revision.
