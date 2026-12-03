# Results Summary

## Project
Rock-Paper-Scissors Image Classification Using CNN

## Dataset source and licence
Laurence Moroney, Rock Paper Scissors Dataset (2019), downloaded from the official TensorFlow archive. The source is described as CC BY 2.0; attribution is preserved in dataset/README.md.

Actual dataset used: 600 images; classes: paper, rock, scissors.
Split: train=420, validation=90, test=90.
Class distribution is balanced at 140/30/30 per class.

## Preprocessing
Images are resized to 64x64, converted to RGB tensors, and scaled to [0, 1]. The improved model adds horizontal-flip augmentation.

## Models and training
Baseline: two convolution blocks (3->16 and 16->32), ReLU, 2x2 max pooling, a 32-unit linear layer, and a 3-class output.
Improved candidate: the same CNN with Dropout(0.30) and horizontal-flip augmentation.
Optimizer: SGD; learning rate: 0.01; momentum: 0.9; batch size: 32; seed: 42; maximum epochs: 15; early-stopping patience: 4.
Baseline best validation accuracy: 0.4778 at epoch 1.
Improved best validation accuracy: 0.8667 at epoch 15.
Selected final model: improved.

## Final unseen-test results
Test loss: 0.571273; test accuracy: 0.7444; correct: 67; incorrect: 23.

Per-class precision/recall: paper P=0.6667, R=0.5333; rock P=0.7692, R=1.0000; scissors P=0.7778, R=0.7000.
Confusion matrix rows=actual and columns=predicted in class order ['paper', 'rock', 'scissors']: [[16, 8, 6], [0, 30, 0], [8, 1, 21]].
The same values are also saved in Evaluation_Results.csv and Confusion_Matrix.csv and shown in the figures.

## Error analysis
The displayed error examples and confidence values are recorded in Error_Analysis.md. Most confused direction: paper -> rock (8 images).

## Limitations and future improvements
The CGI images have plain backgrounds and limited variation, so real-world photographs may be harder. More diverse labelled data and carefully validated augmentation are realistic next steps.

## References
- https://www.tensorflow.org/datasets/catalog/rock_paper_scissors
- https://storage.googleapis.com/download.tensorflow.org/data/rps.zip
- https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip
- https://creativecommons.org/licenses/by/2.0/