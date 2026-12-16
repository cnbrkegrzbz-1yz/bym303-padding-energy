# Effect of Padding Policy and Sequence Length on GPU Energy

BYM303 Analysis of Algorithms term project, topic 3 (NLP/Transformer, IMDB).
Time, RAM/VRAM, GPU and CPU energy, and accuracy/F1 are measured separately for training and inference while fine-tuning DistilBERT, ALBERT, BERT and RoBERTa.

**Group:** 240609043 Baran Kemal Kılıç, 240609009 İrem Serra Onmaz, 240609014 Süleyman Canberk Eğriboz, 240609050 Nihat Güney
Software Engineering, Faculty of Natural Sciences, İstanbul Health and Technology University

**Repository:** https://github.com/cnbrkegrzbz-1yz/bym303-padding-energy
**Paper:** `report/latex/main_en.pdf` (English), `report/latex/main.pdf` (Turkish). Turkish guide: `README.md`.

## 1. Environment
Measurements were taken on:
- Intel Core i7-13650HX, 32 GB RAM, NVIDIA RTX 4050 Laptop 6 GB, Windows 11
- Python 3.11.8, PyTorch 2.11.0 (CUDA 12.8), Transformers 5.27.1, NVIDIA driver 621.01

Requirements:
- **Recomputing the analysis** (Section 3) needs no GPU; Python and the packages suffice.
- **Re-running the experiments** (Section 4) needs an NVIDIA GPU with NVML support (at least 6 GB) and a driver compatible with CUDA 12.8. Core pinning (`src/pinned.py`) is Windows-specific and its core numbers are written for the i7-13650HX (`P_CORES`, `E_CORES`); edit these two lines on another CPU.

## 2. Setup (virtual environment)
In the project folder, with Python 3.11:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

`requirements.txt` is the exact package list of the measurement environment (`pip freeze`). CUDA-enabled PyTorch (`torch==2.11.0+cu128`) comes from PyTorch's own package index, which the `--extra-index-url` line at the top of the file provides. On Linux/macOS activate with `source .venv/bin/activate`. The virtual environment (`.venv/`) is not in the repository; it is recreated with these commands.

## 3. Recomputing the results (no GPU needed)
The raw measurements are in the repository, so every table, figure and number in the paper can be reproduced directly:

```
python src/analyze.py          # tables, paired differences, 95% confidence intervals
python src/stats_extra.py      # numbers for blocks A/P, D (Yelp) and W/M
python src/figures.py          # figures -> figures/ (English: FIG_LANG=en)
python src/predict.py score    # locked Yelp prediction vs. measurement
```

These four commands were tested on a clean clone of the repository and run without errors; the output of `predict.py score` is identical to `results/predict_score.txt`. CPU energy is computed from the power logs in `results/cpu_log/`.

## 4. Re-running the experiments from scratch
### 4.1 Data
- **IMDB:** download https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz and extract it into `data/`, giving `data/aclImdb/train` and `data/aclImdb/test`.
- **Yelp Polarity:** `src/prepare_yelp.py` downloads it from Hugging Face (`fancyzhx/yelp_polarity`).
- **Models and tokenizers** (`distilbert-base-uncased`, `albert-base-v2`, `bert-base-uncased`, `roberta-base`) are downloaded from Hugging Face on first use; an internet connection is required.

The `data/` folder is not in the repository (data licence and size); the steps below recreate it.

### 4.2 CPU energy log (optional)
CPU package energy is computed from a CSV log written by LibreHardwareMonitor about every 2 seconds during the measurements. The log must be in `%USERPROFILE%\IsiKayit\kayitlar\kayit_*.csv` (or `results/cpu_log/`), `;`-separated, with columns `Zaman` (time) and `CPU_Guc_W` (CPU power in W) (`src/cpu_energy.py`). Without the log the GPU measurements are unaffected; only CPU energy stays empty.

### 4.3 Run order
1. `python src/prepare_data.py`: tokenizes IMDB once per tokenizer and caches it, so tokenization is not part of the measurements. Truncation happens when batches are built.
2. `python src/prepare_yelp.py`: prepares the Yelp data for the generalization experiment (block D).
3. `python src/run_all.py`: runs the main matrix (blocks C, A, B; 5 seeds). Each run executes `src/experiment.py` in a separate process and appends its result to `results/runs.jsonl`. If interrupted, the same command resumes where it stopped. **Important:** the script skips runs already present in `results/runs.jsonl`. To measure from scratch, first move the existing `results/runs.jsonl` and `results/runs_ext.jsonl` elsewhere.
4. `src/pinned.py`: runs blocks A, P and D pinned to the performance (P) cores (PROTOKOL addendum 5). `run_all.py` calls `pinned.py p` for these blocks automatically. Records of A, P and D have no `cpu_affinity` field; W and M records do.
5. `python src/predict.py check|lock|score`: predicts training energy from batch widths, calibrated only on the synthetic blocks A and P. `check` compares against IMDB (C), `lock` locks the prediction before the Yelp measurement, `score` compares with the measured values.
6. `python src/ext_all.py`: pre-registered extension blocks (PROTOKOL addendum 8): W (windowed inference) and M (3 epochs); results go to `results/runs_ext.jsonl`, separate from the main data. `src/chain.py` chains all steps (main runs, prediction lock, D, extension blocks).
7. `python src/albert_profile.py`: kernel-level profile of ALBERT vs. BERT (`results/albert_profile.txt`; a diagnostic outside the measurement protocol).
8. The analysis commands of Section 3.

**Duration:** the measured part of the 367 runs totals 19.6 hours; with cooling the GPU to 60 °C, warm-up steps and model loading it takes about 30 hours. During measurement the laptop must be plugged in and the manufacturer's power mode set to "Turbo/Performance"; runs whose GPU power limit drops below 130 W are rejected automatically (PROTOKOL addendum 6).

## 5. Folders
| Path | Contents |
|---|---|
| `src/` | Experiment, analysis, figure and prediction code |
| `results/runs.jsonl`, `results/runs_ext.jsonl` | Raw measurements (one JSON line per run) |
| `results/excluded/` | Runs excluded from the analysis (kept; reasons in PROTOKOL) |
| `results/cpu_log/` | CPU power logs |
| `results/yelp_tahmin.json`, `.sha256` | Prediction locked before Yelp, and its digest |
| `figures/` | Paper figures (PDF/PNG, Turkish and `_en` English) |
| `report/latex/` | Paper sources and PDFs (Turkish, English) |
| `PROTOKOL.md` | Experiment protocol fixed before the measurements, with dated addenda (Turkish) |
| `src/pack.py` | Builds the submission ZIP in `teslim/` |

The protocol was fixed before the measurements, and every later change is recorded with its reason in the addenda of `PROTOKOL.md`.

## 6. Building the paper
In `report/latex/`: `tectonic main_en.tex` (Turkish: `tectonic main.tex`). Tectonic downloads missing LaTeX packages itself. It also builds on Overleaf (compiler: XeLaTeX; put the `figures/` folder next to it).
- `report/literatur_notlari.md`: notes verified against the sources (Turkish).

## Declaration
An AI assistant (Anthropic Claude) was used in preparing the experimental protocol, the code, the statistical analysis and the draft text. All measurements were performed on the authors' hardware.
