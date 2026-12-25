# Approved dataset and split

Laurence Moroney (2019), CGI Rock Paper Scissors, via TensorFlow Datasets:
https://www.tensorflow.org/datasets/catalog/rock_paper_scissors

Official downloads (both returned HTTP 200 during this rebuild):
- https://storage.googleapis.com/download.tensorflow.org/data/rps.zip
- https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip

Phase 1 records CC BY 2.0: https://creativecommons.org/licenses/by/2.0/.
Independent licence reconfirmation remains pending: the creator page
https://laurencemoroney.com/datasets.html returned HTTP 509. The TensorFlow
webpage footer licence is not the dataset licence.

The unchanged split_manifest.csv selects exactly 600 images, balanced at
140 train / 30 validation / 30 test per class. Notebook val corresponds to
manifest validation. Training/validation come from the official training
archive; test comes from the official test archive. Seed: 42. Filename
collection groups remain isolated between splits. Labels: paper=0, rock=1,
scissors=2. The standalone notebook embeds all selected filenames.

audit.json and near_duplicate_review.json preserve historical checks,
not newly executed test-image checks. The old metadata paths begin with
phase3_runtime_data/; their source directory is now preserved locally at
dataset/raw/. Metadata files are unchanged. Previous near-duplicate
checks are heuristic and do not prove subject/asset independence.

This rebuild freshly downloaded/extracted the archives, checked the 510
training/validation file hashes against the approved manifest, checked
their exact file/RGB-pixel uniqueness, reviewed nine representative
training labels, and checked all split filenames, counts and sequence IDs.
Test contents were extracted/copied only: no test image decoding, display,
DataLoader, predictions or metrics. Historical test evaluation exists in
the backup branch; the set cannot be called historically unseen.

Local train/, val/, test/ and raw/ files are ignored by Git. The original
source data and one final baseline checkpoint are preserved in raw/.
The notebook automatically downloads the official archives and rebuilds
exactly the same split on a fresh Colab session, without uploads or this
repository's metadata files. Saved outputs were verified locally on CPU;
Google Colab execution remains unverified.
