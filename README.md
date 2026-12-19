# CerviSight

### Cervical Visual Inspection with Acetic Acid Research Framework

## About

CerviSight is an experimental research codebase for paired-image cervical visual inspection with acetic acid (VIA). Its input is a matched pair of cervical images: one captured before acetic acid is applied (pre-VIA) and one captured after application (post-VIA). The v1 baseline predicts six clinical attributes from this pair, then applies a configured scoring rule to produce a coarse final category. The title describes the project's scope; it is not an expansion of the name into an acronym.

> **Research software only.** CerviSight is not a medical device, has not been established as safe or effective for clinical use, and must not be used to diagnose, screen, triage, or guide treatment. Predictions require independent clinical validation. Do not upload patient images, labels, metadata, or other identifying health information to this repository.

## What It Does

The baseline uses a shared EfficientNet-B4 feature extractor for both images. It pools each feature map, concatenates the pair representations, and sends the combined representation through a shared projection and task-specific heads.

| Prediction head | Baseline labels |
| --- | --- |
| Acetowhite intensity | None, Faint, Dense |
| Lesion margin | Diffuse, Irregular, Sharp |
| Lesion size | 1 quadrant, 1-2 quadrants, 3+ quadrants |
| Squamocolumnar junction (SCJ) | Far, Near, Touching |
| Surface lesion | Flat, Uneven, Nodular |
| Contact bleeding | None, Minor, Definite |

The configured scoring rule sums the six predicted class indices and maps the total to Negative (0-3), Positive (4-8), or Suspicious (9+). This is an experimental software rule, not a clinical guideline or validated decision threshold.

## Preliminary Results

### Primary Research Limitation

The main bottleneck is access to a sufficiently large, representative, and appropriately approved dataset of matched pre- and post-acetic-acid images with reliable clinical labels. The results below come from a validation set of only 12 patients because the available dataset is limited; this is too small to support robust conclusions about generalization or clinical performance. Raw patient data cannot be included in this repository and must only be accessed under the relevant data-use and institutional approvals.

The v1 experiment notes report the following per-task accuracies on a validation set of 12 patients:

| Clinical task | Accuracy |
| --- | ---: |
| Acetowhite intensity | 58.3% |
| Lesion margin | 83.3% |
| Lesion size | 83.3% |
| Squamocolumnar junction (SCJ) | 75.0% |
| Surface lesion | 75.0% |
| Contact bleeding | 83.3% |

These are preliminary descriptive results from a very small validation set, included for transparency rather than as evidence of clinical performance. They are not a benchmark, independent validation, or a claim of generalization. The small sample makes each estimate highly uncertain; these values should not be used to compare systems or support clinical decisions. The underlying data, predictions, checkpoints, and detailed experiment artifacts remain private and are not included here.

## Repository Layout

```text
src/
  configs/       Baseline model and experiment configuration
  dataset/       Paired-image dataset and augmentation utilities
  evaluation/    Metrics, reports, and plotting components
  inference/     Pair discovery, prediction, and batch inference
  models/        EfficientNet-B4 backbone and clinical task heads
  preprocessing/ Image preprocessing utilities
  training/      Trainer, losses, optimizer, scheduler, and stopping logic
  utils/         Shared experiment and scoring helpers
docs/             Public project notes and experiment outline
```

Local datasets, checkpoints, generated experiment results, internal research notes, and notebooks are intentionally excluded from the public repository. Existing notebooks contain saved outputs and machine-specific paths, so they should be reviewed and sanitized before being shared separately.

## Setup

Use a Python version supported by your installed PyTorch and TorchVision builds. Install a PyTorch build that matches your operating system and accelerator using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the project dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy pandas opencv-python scikit-learn matplotlib tqdm
```

The model uses TorchVision's pretrained EfficientNet-B4 weights. The first model initialization may download those weights if they are not already cached. A CUDA-capable PyTorch installation is optional; inference code falls back to CPU when CUDA is unavailable.

## Local Data

No dataset is included or distributed with this repository. Access, consent, licensing, and institutional approvals for any data used with this code are the user's responsibility. Keep all data on approved storage and out of Git history, notebook outputs, logs, screenshots, and issue attachments.

The baseline dataset loader expects a local layout similar to:

```text
dataset/
  images/
  train.csv
  val.csv
```

The split CSVs are expected to contain paired image filenames (`pre_image`, `post_image`), a `case_id`, and the label columns consumed by the loader: `acetowhite_intensity`, `lesion_margin`, `lesion_size`, `scj_tz_involvement`, `surface_aw_lesion`, `contact_bleeding`, `total_score`, and `final_class`. Keep these files private; `.gitignore` excludes the entire `dataset/` directory and CSV files throughout the project.

## Using The Code

The main Python components live under `src/`. `BaselineModel` accepts two image tensors shaped `[batch, 3, height, width]` and returns logits for the six task heads. `Predictor` provides single-pair prediction, while `Inferencer` discovers image pairs and processes a directory using a trained checkpoint.

This v1 workspace does not currently include a packaged command-line interface, a maintained end-to-end training entrypoint, or a checkpoint intended for public distribution. Training and inference therefore require wiring the existing components to an approved local dataset and a compatible checkpoint. The default configuration is in `src/configs/baseline_config.py`.

## Current Scope And Limitations

- The implementation is an experimental baseline, not a clinically validated system.
- No data, trained checkpoint, benchmark claim, or reproducible public evaluation protocol is provided here.
- Performance may vary across institutions, devices, populations, image acquisition protocols, and label practices.
- Predictions can be wrong or poorly calibrated; human clinical judgment must not be replaced by this code.
- The repository has no license file yet. All rights are reserved unless a license is added by the project owner.
## Data-Safe Publishing

The root `.gitignore` excludes the private source folders (`dataset/`, `IARC/`, and `pseudo_dataset/`), CSV and image files, model checkpoints, experiment artifacts, saved notebooks, and internal research notes. Before publishing, verify that no private files were previously staged or committed. `.gitignore` does not remove files already in Git history; if sensitive data has ever been committed, treat it as exposed and follow your institution's incident and history-removal process before making the repository public.
