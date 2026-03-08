# Private Prompt-Tuning for LLMs with Local Differential Privacy

Research implementation of **LDP-protected soft prompt-tuning** for large language models.

> **Core claim:** Because soft prompt-tuning trains only `k × d` parameters (e.g. 15,360 for k=20, d=768), the LDP noise constitutes a far smaller fraction of the meaningful gradient space compared to full fine-tuning — yielding a dramatically better privacy-utility tradeoff.

---

## Project Structure

```
Experiment/
├── app.py                        # Streamlit dashboard (all figures)
├── requirements.txt
├── experiments/
│   └── run_experiments.py        # Master experiment runner
├── src/
│   ├── ldp_mechanism.py          # LDP mechanisms + sensitivity analysis
│   ├── model.py                  # Frozen LLM + soft prompt
│   ├── trainer.py                # LDP training loop
│   ├── data_utils.py             # SST-2 / AG News loaders
│   └── attack.py                 # Membership inference attack
└── results/                      # JSON experiment outputs (auto-generated)
```

---

## Setup

### Requirements

- Python **3.10** (required — torch wheels target 3.10)
- ~4 GB disk (model weights + datasets cache)
- GPU optional but recommended

### 1 — Clone and enter the project

```bash
git clone <your-repo-url>
cd Experiment
```

### 2 — Create virtual environment with Python 3.10

```bash
python3.10 -m venv venv
source venv/bin/activate        # Linux / macOS
# OR
venv\Scripts\activate           # Windows
```

> **Important:** Use `python3.10` explicitly. If you create the venv with `python3` and your system default is 3.11/3.12, torch will not install correctly.

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Verify

```bash
python3 -c "import torch, transformers, autodp; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

Expected output:
```
torch: 2.x.x | CUDA: True   # (or False if CPU-only)
```

---

## Running Experiments

```bash
python3 experiments/run_experiments.py
```

This sequentially runs:

| Experiment | Description | Time (CPU) |
|---|---|---|
| E4 — Sensitivity Analysis | Theoretical SER table, no training | ~2 sec |
| E1/E2 — Epsilon Sweep | Baseline + LDP at ε ∈ {∞, 10, 8, 5, 2, 1, 0.5} | ~25–40 min |
| E3 — Prompt Length Ablation | k ∈ {5, 10, 20, 50} × {baseline, ε=2} | ~15–20 min |
| E5 — Membership Inference | Loss-gap MIA proxy per ε level | ~10 min |

Results are saved as JSON to `results/`.  
**The dashboard works on the theoretical tabs immediately — you do not need to wait for training.**

### Run a single epsilon only (fast test)

Edit the top of `experiments/run_experiments.py`:

```python
EPSILON_SWEEP  = [float("inf"), 2.0]   # just baseline + one LDP run
PROMPT_LENGTHS = [20]                   # single ablation point
NUM_EPOCHS     = 3                      # fewer epochs
TRAIN_SIZE     = 500                    # smaller dataset
```

---

## Streamlit Dashboard

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

Tabs available:

| Tab | Content |
|---|---|
| Privacy–Utility Tradeoff | Accuracy vs ε (empirical + theoretical) |
| Sensitivity Analysis | SER table, noise-power comparison |
| Membership Inference | MIA risk proxy vs ε |
| Prompt Length Ablation | k sweep results |
| Training Curves | Per-epoch loss/accuracy by ε |
| Methodology | Full threat model, formulas, comparison vs DP-SGD |

> Tabs 2 and 6 (Sensitivity Analysis, Methodology) are fully populated from theory — no training required.

---

## Key Concepts

### Why LDP, not Central DP (DP-SGD)?

| | DP-SGD (Central DP) | This work (LDP) |
|---|---|---|
| Who adds noise? | Server, after aggregation | Each client, locally |
| Trust requirement | Trusted curator | No trusted party |
| Threat model | Honest-but-curious server | Malicious server |

### Sensitivity Efficiency Ratio (SER)

$$\text{SER} = \frac{N_{\text{model}}}{k \times d}$$

For DistilBERT (N ≈ 66M) with k=20, d=768:

$$\text{SER} = \frac{66{,}362{,}880}{20 \times 768} \approx 4{,}320$$

The noise impacts **4,320× fewer parameters** than full fine-tuning at the same ε.

### LDP Noise Injection (per training step)

```
1. Compute gradient:  g = ∇L(prompt; x_i)
2. Clip:              g = g / max(1, ‖g‖₂ / C)
3. Add noise:         g̃ = g + N(0, σ²I)
4. Update:            P = P − η·g̃

where:  σ = C · √(2 ln(1.25/δ)) / ε
```

---

## Datasets

Downloaded automatically on first run via HuggingFace `datasets`:

| Dataset | Task | Classes |
|---|---|---|
| SST-2 (GLUE) | Sentiment classification | 2 |
| AG News | Topic classification | 4 |

Default experiment uses SST-2. Switch in `run_experiments.py`:
```python
DATASET = "agnews"
```

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'torch'` inside activated venv**  
Your venv Python version does not match where `pip` installed packages. Recreate with `python3.10 -m venv venv` explicitly.

**`pip install` says "Defaulting to user installation"**  
Your venv is not writable or `pip` is resolving to a system pip. Use `venv/bin/pip install -r requirements.txt` directly.

**Slow training on CPU**  
Reduce `TRAIN_SIZE = 500`, `NUM_EPOCHS = 3`, and `EPSILON_SWEEP = [float("inf"), 2.0, 0.5]` in `run_experiments.py`.

**HuggingFace download errors**  
Set the cache directory explicitly:
```bash
export HF_HOME=/your/fast/disk/.cache/huggingface
```

---

## Citation / Paper

> *Private Prompt-Tuning for Large Language Models with Local Differential Privacy Constraint*  
> 2026
