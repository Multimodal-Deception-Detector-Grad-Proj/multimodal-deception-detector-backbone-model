# Training with Weights & Biases (W&B) & Hugging Face Hub

Quick setup guide for running fusion experiments, logging to W&B, and uploading checkpoints to Hugging Face Hub.

---

## 1. One-Time Setup

Install/update dependencies inside your virtual environment (`mmd_venv`):

```bash
pip install -r requirements.txt
```

Log in to both services locally (never commit API keys or tokens):

```bash
# Weights & Biases
wandb login

# Hugging Face Hub (needs a token with write access to the org)
huggingface-cli login
# (or: hf auth login)
```

*(Optional)* Override the default org/project with environment variables:

```bash
export WANDB_ENTITY="multimodal-deception-detector-backbone-model"
export WANDB_PROJECT="multimodal-deception-detector-backbone-model"
export HF_ORG="multimodal-deception-detector-backbone-mod"
```

---

## 2. Example Training Commands

### A. Train + Log to W&B Only
```bash
python -m src.training.train_fusion \
  --config configs/rounds/r0_baseline.yaml \
  --use-wandb \
  --round round-0 \
  --owner youssef \
  --hypothesis "Round 0 baseline"
```

### B. Train + Log to W&B + Push to Hugging Face Hub
Only uploads if `val/auc_roc >= 0.60`:

```bash
python -m src.training.train_fusion \
  --config configs/rounds/r0_baseline.yaml \
  --use-wandb \
  --round round-0 \
  --owner youssef \
  --hypothesis "Round 0 baseline" \
  --push-hf \
  --hf-min-auc 0.60
```

### C. Child Ablation (Round 1) Linking to a Parent Hash
```bash
python -m src.training.train_fusion \
  --config configs/rounds/r1_span_qkv.yaml \
  --use-wandb \
  --round round-1 \
  --owner youssef \
  --parent-hash a1b2c3d4e5 \
  --hypothesis "Enable span QKV attention" \
  --push-hf \
  --hf-min-auc 0.60
```

### D. Local-Only / Offline Run (No W&B, No HF)
```bash
python -m src.training.train_fusion \
  --config configs/rounds/r0_baseline.yaml \
  --no-wandb
```

---

## 3. Useful Flags

| Flag | Purpose |
|---|---|
| `--use-wandb` / `--no-wandb` | Enable or disable W&B logging |
| `--round` | Round tag / W&B group (e.g., `round-0`, `round-1`) |
| `--owner` | Your name/initials for tagging |
| `--parent-hash` | 10-char `config_hash` of the baseline run you branched from |
| `--hypothesis` | Short note on what this run tests |
| `--force-duplicate` | Bypass W&B duplicate-run protection |
| `--push-hf` | Stage & upload best checkpoint + metadata to private HF repo |
| `--hf-org` | HF organization slug (defaults to `HF_ORG` env var) |
| `--hf-min-auc` | Minimum `val_auc_roc` required to upload to HF |
| `--keep-hf-staging` | Keep `tmp/hf_staging/...` locally after upload (gitignored) |
| `--eval-test` | Run frozen test evaluation (only use after tuning is finished) |

---

## 4. Where Everything Is Saved

* **Local checkpoint:** `checkpoints/fusion/fusion_seed<seed>.pt`
* **Local metrics & predictions:** `outputs/fusion/`
* **W&B dashboard:** `https://wandb.ai/<WANDB_ENTITY>/<WANDB_PROJECT>`
* **HF model repo:** `https://huggingface.co/<HF_ORG>/mdd-fusion-<config_hash>` (private; contains checkpoint, `config_resolved.yaml`, `val_metrics.json`, and generated `README.md` model card)
