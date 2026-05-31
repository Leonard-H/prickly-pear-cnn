# CNN Wildlife Classification

This repository contains training, evaluation, and analysis code for wildlife image classification on two datasets:

- `17/` (From the [Prickly Pear Project Kenya](https://www.zooniverse.org/projects/peter-dot-stewart/prickly-pear-project-kenya) dataset; used by `main.py`) This uses the 17 most common labels in the dataset (excluding 'noanimalpresent')
- `13/` (From the same project, but only the 13 most common labels. Here, training and testing was done on different camera sites.)
- `serengeti/` (From the [Snapshot Serengeti Dataset](https://www.zooniverse.org/projects/zooniverse/snapshot-serengeti) dataset; used by `main_s.py`; 16 most common labels were used)

The intended workflow is to edit one entry script, run it, and leave utility modules unchanged.

## Quick Start

1. Set up a Python environment with the required packages:
   `torch`, `torchvision`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `Pillow`.
2. Ensure dataset folders and CSVs exist:
   - `17/dataframes/...`, `17/ac_verified/...`, `17/models/...`
   - `serengeti/dataframes/...`, `serengeti/testing/...`, `serengeti/models/...`
3. Choose your entry script:
   - `python main.py` for AC (`17`) experiments.
   - `python main_s.py` for Serengeti experiments.

## Main Workflow

### 1) AC dataset (`main.py`)

Edit `main.py` to choose what to run:

- Training calls (for example `train_with_ground_truth(...)`)
- Model checkpoint paths
- Which evaluation block is active
- Which plots/heatmaps to generate

Current active example in `main.py` evaluates:

- `unbalanced_66gt`
- `unbalanced_100gt`
- `unbalanced_100gt_ta` (TrivialAugment)

and generates:

- per-model printed metrics tables
- normalized confusion matrices
- species recall heatmap via `print_species_accuracy_heatmap(...)`

### 2) Serengeti dataset (`main_s.py`)

Edit `main_s.py` similarly for Serengeti:

- Training function: `train_with_ground_truth_s(...)`
- Checkpoint loading for Serengeti models
- Evaluation / comparison blocks and plots

Use `main_s.py` as the single control script for Serengeti runs; utility files do not need edits for typical experiments.

## What Each File Does

- `main.py`: Primary experiment driver for prickly pear (`17`) data.
- `main_s.py`: Primary experiment driver for Serengeti data.
- `model.py`: Core model/data helpers.
  - Reads dataframes (`get_df`, `get_df_s`)
  - Builds transforms (`get_transform`)
  - Loads checkpoints (`load_model`)
  - Trains/evaluates base model loops (`train`, `evaluate`)
  - Dataset balancing and augmentation utilities
- `training_utils.py`: Higher-level training orchestration.
  - `train_and_eval(...)`
  - `train_with_ground_truth(...)`
- `AnimalDataset.py`: Dataset classes.
  - `AnimalDataset` (Prickly Pear)
  - `SerengetiAnimalDataset` (Serengeti)
  - Augmented wrappers used during training
- `eval_utils.py`: Metrics and evaluation logic.
  - Confusion matrix + per-class metrics
  - Volunteer metric evaluation
  - Metrics display/export helpers
- `heatmap.py`: Plotting heatmaps.
  - Normalized confusion matrix heatmap
  - Cross-model species recall heatmap
- `generate_model_results.py`: Generates per-image prediction summaries (entropy, correctness, etc.) for analysis.
- `plot_accuracy_trends.py`: Entropy/accuracy trend plots and model-comparison plotting utilities.
- `populate.py`: Dataset image download/population scripts for Serengeti directories.
- `sample_size.py`: Find sample size distributions of training sets
- `main_eval.py`: All evaluation of species by species recall accuracy in one file
- `main_pp_s.py`: Training models that were pretrained on serengeti and fine tuned on prickly pear.
- `*_detect.py`: All functionality for training with bounding boxes.

## Data and Outputs

- Raw/derived data are expected under `17/`, `19/`, and `serengeti/`.
- Typical generated outputs are images/PDFs/CSVs in the project root or dataset folders.
- Model checkpoints are `.pth` files (ignored by git via `.gitignore`).

## Recommended Editing Practice

- Keep all experiment-specific changes in `main.py` or `main_s.py`.
- Treat utility modules (`model.py`, `eval_utils.py`, `heatmap.py`, etc.) as stable unless changing shared behavior intentionally.
- When running a new experiment, duplicate an existing block in the relevant main script and adjust:
  - dataframe path
  - checkpoint path(s)
  - output filenames
  - plot calls

## Notes

- Some blocks in `main.py`/`main_s.py` are intentionally commented templates for quick switching between experiments.
- If a script references a variable from a commented block, either uncomment its definition or disable the dependent call.
