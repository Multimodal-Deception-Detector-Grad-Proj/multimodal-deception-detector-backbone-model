# Multimodal Deception Detection

## Setup, Training & Fine-Tuning Runbook

This runbook describes the environment setup, dataset download, shared
split preparation, feature extraction, baseline training, and
fine-tuning workflow for the multimodal deception-detection project.

------------------------------------------------------------------------

## Prerequisites & Environment Rules

-   **Operating system:** Use **Ubuntu/Linux** or **Ubuntu under WSL2**.
    Native Windows is unsupported because of OpenFace and WhisperX
    dependencies.
    -   **WSL2 users:** Clone the repository inside the Linux filesystem
        (for example, `~/projects/...`), **not** under `/mnt/c`. I/O
        across `/mnt/c` can make feature extraction 5--10× slower.
-   **Disk space:** Reserve **at least 20 GB of free space** for raw
    videos (\~1.4 GB), OpenFace models and build artifacts, Hugging Face
    caches, and extracted `.pt` tensors.

------------------------------------------------------------------------

## 1. Install System & Python Dependencies

### 1.1 System Packages & OpenFace

Install the required system packages:

``` bash
sudo apt update
sudo apt install -y git ffmpeg build-essential cmake
```

Build and install
[OpenFace](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Unix-Installation),
which is required for visual feature extraction:

``` bash
cd ~
git clone https://github.com/TadasBaltrusaitis/OpenFace.git
cd OpenFace
bash download_models.sh
sudo bash install.sh
```

Verify that the `FeatureExtraction` binary was compiled and is
executable:

``` bash
command -v FeatureExtraction || find ~/OpenFace -type f -name FeatureExtraction -executable -print
```

> **Note:** If `FeatureExtraction` is not on your `PATH`, copy its full
> path into `visual.openface_bin` in `configs/base_config.yaml`.

### 1.2 Create a Python 3.12 Virtual Environment

From the repository root, create the virtual environment. Install
**PyTorch first**, using a build that matches your GPU's CUDA version
from the [PyTorch installation
selector](https://pytorch.org/get-started/locally/). Then install the
remaining requirements.

``` bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 1. Install PyTorch for your CUDA version first.
# Example: CUDA 12.4
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Install the remaining project dependencies.
python -m pip install -r requirements.txt
python -m pip install typeguard
python -m pip check
```

### 1.3 Verify the Environment

Before downloading the dataset, verify GPU access, OpenCV, and the test
suite:

``` bash
nvidia-smi

python -c "import torch, cv2; print('Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/ -v
```

> **WSL2 GPU note:** Install the NVIDIA GPU driver on Windows only.
> Inside WSL2, install the Linux CUDA-enabled PyTorch wheel shown above.

------------------------------------------------------------------------

## 2. Download the Gated Dataset into `data/raw`

Each teammate must request access to
[`dandyidk/Multi-Modal-Lie-Detection`](https://huggingface.co/dandyidk/Multi-Modal-Lie-Detection)
on Hugging Face and authenticate locally.

``` bash
huggingface-cli login
# Alternatively, with huggingface_hub >= 1.0:
hf auth login

huggingface-cli whoami
```

> **Security:** Never share your Hugging Face access token with
> teammates or commit it to the repository.

From the repository root, download only the `deception` and `truth`
folders:

``` python
from src.dataset.visual_dataset import HFDatasetLoader

loader = HFDatasetLoader(
    repo_id="dandyidk/Multi-Modal-Lie-Detection",
    local_dir="data/raw",
    folders=("deception", "truth"),
    allow_patterns=("deception/**", "truth/**"),
)

print(loader.download())
```

> **Important:** Setting `folders` alone does not filter
> `snapshot_download`. Keep
> `allow_patterns=("deception/**", "truth/**")` so that only the
> required folders are downloaded.
>
> If a download is interrupted, resume it with
> `loader.download(force=True)`.

Expected directory layout:

``` text
data/
└── raw/
    ├── deception/
    │   └── {dataset}/{gender}/{speaker}/{clip}.mp4
    └── truth/
        └── {dataset}/{gender}/{speaker}/{clip}.mp4
```

------------------------------------------------------------------------

## 3. Generate or Verify the Shared Split Manifest

All teammates **must use the exact same**
`data/splits/subject_isolated_splits.csv` file for training and
evaluation. This ensures that speaker-isolated splits remain identical
across experiments.

-   **If `data/splits/subject_isolated_splits.csv` is already shared in
    the repository or drive:** Do **not** regenerate it.
-   **If building it for the first time:** Run:

``` bash
python -m src.dataset.build_splits \
  --raw-dir data/raw \
  --output data/splits/subject_isolated_splits.csv \
  --n-splits 7 \
  --seed 42
```

### 3.1 Verify Manifest Paths

Verify that every clip listed in the manifest resolves to a valid video
file on disk:

``` python
import pandas as pd
from pathlib import Path

raw_dir = Path("data/raw")
manifest = pd.read_csv("data/splits/subject_isolated_splits.csv")

missing = [
    p for p in manifest["relative_path"]
    if not (Path(p).is_file() or (raw_dir / p).is_file())
]

print(f"Manifest clips: {len(manifest)}; missing video paths: {len(missing)}")

if missing:
    print("Examples:", missing[:5])
    raise SystemExit(1)
```

------------------------------------------------------------------------

## 4. Feature Extraction & Baseline Training

Run the following commands **in order**, from the repository root, with
`.venv` activated.

### 4.1 Optional Audio Quality Report

Inspect the audio quality-gate report before extraction:

``` bash
python -m src.extractors.audio.extract_audio quality-report \
  --manifest data/splits/subject_isolated_splits.csv
```

### 4.2 Fit Audio Normalization Statistics and Extract Audio

Fit normalization statistics using the **training split only**, then
extract audio features as `.pt` tensors:

``` bash
python -m src.extractors.audio.extract_audio fit-stats \
  --manifest data/splits/subject_isolated_splits.csv

python -m src.extractors.audio.extract_audio extract \
  --manifest data/splits/subject_isolated_splits.csv
```

### 4.3 Extract Text Features

Transcribe using WhisperX, align the transcript to the 25 FPS timeline,
and export DeBERTa text features as `.pt` tensors:

``` bash
python -m src.extractors.text.export_text \
  --config configs/base_config.yaml \
  --splits-csv data/splits/subject_isolated_splits.csv
```

### 4.4 Extract Visual Features and Train the Visual Baseline

Extract OpenFace and ViT visual features, then run the standalone visual
GRU baseline:

``` bash
python -m src.training.train_visual \
  --config configs/base_config.yaml
```

### 4.5 Train the Multimodal Fusion Model

Train the multimodal fusion model using validation for model selection.
Keep the test split locked:

``` bash
python -m src.training.train_fusion \
  --config configs/train_fusion.yaml
```

### 4.6 Extraction & Training Notes

-   **Artifact locations:** Processed tensors are saved under:
    -   `data/processed/audio`
    -   `data/processed/text`
    -   `data/processed/visual`
-   **Inspect failure logs before fusion:** `MultimodalFusionNet`
    handles missing modalities gracefully without crashing. As a result,
    a silent extraction failure could go unnoticed. Inspect extractor
    logs and failure reports before starting fusion training.
-   **Understand how fusion backbones are initialized:**
    -   `train_visual` exports visual `.pt` features and trains a
        standalone visual classifier using `val_frac` and `test_frac` in
        `base_config.yaml`. **Do not compare its metrics directly** with
        results based on `subject_isolated_splits.csv`.
    -   By default, `train_fusion` trains the **Audio CNN**, **Visual
        GRU**, and all **three modality projectors** end-to-end from
        scratch. `visual_checkpoint` and `audio_checkpoint` are
        optional.
    -   DeBERTa embeddings remain frozen.

------------------------------------------------------------------------

## 5. Fine-Tuning & Experimentation Protocol

### 5.1 Hard Rules

1.  **Never tune on the test split.**
    -   Keep `eval.run_test: false` in `configs/train_fusion.yaml`
        during all hyperparameter searches.
    -   Tune decision thresholds strictly on the validation split
        (`val`) using **Macro-F1**.
2.  **Keep tensor shapes synchronized.**
    -   Audio: `(200, 64)`
    -   Visual: `(200, 58)`
    -   Text: `(56, 768)`
    -   These shapes are enforced on the shared **25 FPS (8.0-second)**
        timeline by `src/common/constants.py`.
    -   Change them only if you update both the extractors and
        `train_fusion.yaml` together.
3.  **Log every run.**
    -   Save each experiment's YAML configuration, Git commit hash, and
        `pip freeze` output alongside its validation metrics.

### 5.2 Recommended Tuning Order

#### Stage 1 --- Single-Seed Baseline (`seeds: [42]`)

-   Run `train_fusion.yaml` with the default settings:
    -   `use_interaction: true`
    -   `use_softmax_gate: true`
    -   `lambda_conflict: 0.0` or `0.1`, with
        `conflict_validated: false`
-   Confirm that:
    -   Validation loss decreases smoothly.
    -   Validation AUC-ROC exceeds `0.50`.
    -   No `NaN` warnings appear.

#### Stage 2 --- Learning Rates & Backbone Scaling

Tune the following parameters:

  ------------------------------------------------------------------------------
  Parameter                               Suggested values Purpose
  --------------------------- ---------------------------- ---------------------
  `train.lr`                              `3e-4` to `1e-3` Overall learning rate

  `train.weight_decay`                    `1e-4` to `1e-2` Weight regularization

  `train.batch_size`                          `16` or `32` Batch size

  `train.backbone_lr_scale`            `0.1`, `0.3`, `1.0` Scales the learning
                                                           rate of temporal
                                                           backbones relative to
                                                           projectors and fusion
                                                           layers
  ------------------------------------------------------------------------------

`train.backbone_lr_scale` controls the learning rate of the temporal
backbones (`AudioCNN` and `Visual GRU`) relative to the randomly
initialized projectors and fusion layers.

#### Stage 3 --- Regularization & Fusion Architecture Ablations

-   **Modality dropout (`model.p_drop`):** Test `0.1`--`0.3` to reduce
    the risk of one dominant modality starving the others of learning
    signal.
-   **Auxiliary supervision (`loss.lambda_aux`):** Test `0.1`--`0.5` to
    keep unimodal representations discriminative when modalities are
    dropped out.
-   **Architectural switches:**
    -   Compare `model.use_softmax_gate: true` against `false` (uniform
        averaging).
    -   Compare `model.use_interaction: true` against `false`
        (global-only baseline).
    -   Evaluate using validation **Macro-F1** and **AUC-ROC**.

#### Stage 4 --- Level-1 Conflict Head (`Block 10`)

-   Keep `model.conflict_validated: false` and
    `conflict_detach_inputs: true` while training the self-supervised
    audio-visual alignment head with `loss.lambda_conflict > 0`.
-   Enable `conflict_validated: true` **only after** verifying on
    validation clips that `ConflictHead.sync_gap()` is clearly positive:
    -   Shifted audio should produce higher conflict than correctly
        aligned audio.

#### Stage 5 --- Final Multi-Seed Training & Frozen Test Evaluation

After hyperparameters are finalized using validation performance:

1.  Run all configured seeds in `train.seeds`.
2.  Enable test evaluation **once**, using `--eval-test`.
3.  Generate the final subject-bootstrapped test metrics and confidence
    intervals.

``` bash
python -m src.training.train_fusion \
  --config configs/train_fusion.yaml \
  --eval-test
```

> **Final evaluation rule:** Do not use test results to make further
> model, hyperparameter, or threshold decisions. The test set is
> reserved for the final evaluation after the experimentation process is
> complete.

------------------------------------------------------------------------

## 6. Run Completion Checklist

Use this checklist before considering an experiment complete:

-   [ ] System dependencies and OpenFace are installed and verified.
-   [ ] Python 3.12 virtual environment is active and dependencies pass
    `pip check`.
-   [ ] GPU access and the project test suite have been verified.
-   [ ] Hugging Face dataset access is configured locally.
-   [ ] Only the required `deception` and `truth` folders have been
    downloaded.
-   [ ] The shared subject-isolated split manifest is being used.
-   [ ] Every manifest video path resolves successfully.
-   [ ] Audio, text, and visual extraction completed and failure logs
    were inspected.
-   [ ] Fusion training used validation only during tuning.
-   [ ] Run configuration, Git commit hash, and `pip freeze` output were
    saved.
-   [ ] Final test evaluation was run only after hyperparameters were
    frozen.
