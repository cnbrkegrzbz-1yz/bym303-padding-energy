# Effect of Padding Policy and Sequence Length on GPU Energy

BYM303 Analysis of Algorithms term project, topic 3 (NLP/Transformer, IMDB).
Time, RAM/VRAM, GPU and CPU energy, and accuracy/F1 are measured separately for training and inference while fine-tuning DistilBERT, ALBERT, BERT and RoBERTa.

Authors: 240609043 Baran Kemal Kılıç, 240609009 İrem Serra Onmaz, 240609014 Süleyman Canberk Eğriboz, 240609050 Nihat Güney.

## Environment
- Intel Core i7-13650HX, 32 GB RAM, NVIDIA RTX 4050 Laptop 6 GB, Windows 11
- Python 3.11.8, PyTorch 2.11.0 (CUDA 12.8), Transformers 5.27.1, NVIDIA driver 621.01
- Setup: `python -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`
- CPU package power is logged to CSV about every 2 seconds with LibreHardwareMonitor (`src/cpu_energy.py` matches this log to the runs).

## Reproducing the experiments
1. `src/prepare_data.py`: tokenizes IMDB once per tokenizer and caches it, so tokenization is not part of the measurements. Truncation happens when batches are built.
2. `src/prepare_yelp.py`: prepares the Yelp data for the generalization experiment (block D).
3. `src/run_all.py`: runs the main matrix (blocks C, A, B; 5 seeds). Each run executes `src/experiment.py` in a separate process and appends its result to `results/runs.jsonl`. If interrupted, the same command resumes where it stopped.
4. `src/pinned.py`: runs blocks A, P and D pinned to the performance (P) cores (PROTOKOL addendum 5). Records of A, P and D have no `cpu_affinity` field; these blocks were always launched through `pinned.py` by `run_all.py` (`run_all.py` calls `pinned.py p` for A/P/D; W and M records do carry the field).
5. `src/predict.py`: predicts training energy from batch widths, calibrated only on the synthetic blocks A and P. `check` compares against IMDB (C), `lock` locks the prediction before the Yelp measurement, `score` compares with the measured values.
6. `src/analyze.py`: produces the tables, paired differences and 95% confidence intervals. `src/figures.py` writes the figures to `figures/` (`FIG_LANG=en` produces the English `*_en` versions).
7. `src/ext.py` and `src/ext_all.py`: pre-registered extension blocks (PROTOKOL addendum 8): W (windowed inference) and M (3 epochs). Results go to `results/runs_ext.jsonl`, separate from the main data. `src/chain.py` chains the main runs, the prediction lock, D and the extension blocks.
8. `src/stats_extra.py`: produces the A/P, D (Yelp) and W/M numbers in the paper. `src/albert_profile.py`: kernel-level profile of ALBERT vs. BERT (`results/albert_profile.txt`; a diagnostic outside the measurement protocol).
9. `src/pack.py`: builds the submission ZIP in `teslim/` (virtual environment, raw data and backups excluded).

The protocol was fixed before the measurements, and every later change is recorded with its reason in the addenda of `PROTOKOL.md` (Turkish). Runs excluded from the analysis were not deleted; they are kept in `results/excluded/`.

## Paper
- `report/latex/main_en.tex` / `main_en.pdf`: English paper in IEEE conference format. Build: `tectonic main_en.tex`.
- `report/latex/main.tex` / `main.pdf`: the original Turkish paper.
- `report/literatur_notlari.md`: notes verified against the sources (Turkish).
