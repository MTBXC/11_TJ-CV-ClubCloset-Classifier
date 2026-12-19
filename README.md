# TJ CV Club: Closet Classifier

A computer vision competition project for classifying 28×28 grayscale clothing images into 10 Fashion-MNIST categories. The final submission used a probability ensemble of Wide ResNet-16-8 models trained from scratch.

## Competition result

- **Private leaderboard:** 0.96400 accuracy
- **Final placement:** 2nd of 7 teams
- **Final ensemble:** 21 WRN-16-8 models
- **Best cross-validated ensemble:** OOF accuracy 0.9644 across all 60,000 training examples

The final full-data blend included models without a held-out fold, so its score is reported separately from the OOF estimate.

## Method

- Normalize grayscale pixels from `[0, 255]` to `[0, 1]`.
- Train WRN-16-8 models with AdamW and a warmup-plus-cosine learning-rate schedule.
- Apply random crop, horizontal flip and random erasing. Selected model families also use CutMix.
- Evaluate with stratified five-fold cross-validation and combine out-of-fold predictions.
- Average class probabilities across model families; use horizontal-flip test-time augmentation for compatible models.
- Blend CV models with models trained on all 60,000 labeled examples.

The competition rules required training only on `train.csv`; no external pretrained weights or test-set pseudo-labels were used.

## Code

- `train_closet.py` — model definitions, augmentation, training loop, checkpointing and prediction export.
- `cv_summary.py` — combines fold predictions and calculates out-of-fold metrics.
- `cv_blend.py` — blends cross-validated model families.
- `cv_full_blend.py` — combines CV predictions with models trained on the full training set.

## Running on Kaggle

1. Create a Kaggle Notebook and attach the competition dataset with **Add Input**.
2. Add these Python files to the notebook working directory, or clone this repository in the notebook.
3. Enable a GPU accelerator.
4. Train one fold, for example:

   ```bash
   python train_closet.py v010_crop4-flip-erase-cutmix-amp-e200-cv0
   ```

5. Repeat for folds `cv1` through `cv4`, then use `cv_summary.py` to assemble out-of-fold and test probabilities.

The 21-model final ensemble requires multiple long GPU runs. Start with one fold or a shorter run when learning the pipeline.

## Data and artifacts

Competition CSV files, credentials, model weights, prediction arrays and submission files are intentionally excluded from this repository. Attach the official competition data in Kaggle to run the code.
