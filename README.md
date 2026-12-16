# Doldurma Politikası ve Dizi Uzunluğunun GPU Enerjisine Etkisi

BYM303 Algoritma Analizi dönem projesi, konu 3 (NLP/Transformer, IMDB).
DistilBERT, ALBERT, BERT ve RoBERTa'nın ince ayarında süre, RAM/VRAM, GPU ve CPU enerjisi ile doğruluk/F1, eğitim ve çıkarım için ayrı ayrı ölçülür.

## Ortam
- Intel Core i7-13650HX, 32 GB RAM, NVIDIA RTX 4050 Laptop 6 GB, Windows 11
- Python 3.11.8, PyTorch 2.11.0 (CUDA 12.8), Transformers 5.27.1, NVIDIA sürücüsü 621.01
- Kurulum: `python -m venv .venv` ve ardından `.venv\Scripts\pip install -r requirements.txt`
- CPU paket gücü, LibreHardwareMonitor ile yaklaşık 2 saniyede bir CSV'ye kaydedilir (`src/cpu_energy.py` bu kaydı koşularla eşleştirir).

## Deneyi yeniden üretme
1. `src/prepare_data.py`: IMDB'yi her tokenizer için bir kez token'lara çevirip önbelleğe alır; böylece tokenizasyon ölçüme girmez. Kesme, gruplar kurulurken yapılır.
2. `src/prepare_yelp.py`: genelleme deneyi (D bloğu) için Yelp verisini hazırlar.
3. `src/run_all.py`: ana matrisi (C, A, B blokları; 5 seed) çalıştırır. Her koşu `src/experiment.py` ile ayrı bir süreçte yürür, sonuç `results/runs.jsonl` dosyasına eklenir. Yarıda kalırsa aynı komut kaldığı yerden sürer.
4. `src/pinned.py`: A, P ve D bloklarını hızlı (P) çekirdeklere sabitleyerek çalıştırır (PROTOKOL Ek 5). A, P ve D kayıtlarında `cpu_affinity` alanı yoktur; bu bloklar `run_all.py` üzerinden her zaman `pinned.py` ile başlatıldı (`run_all.py` A/P/D için `pinned.py p` çağırır; W ve M kayıtlarında alan vardır).
5. `src/predict.py`: grup genişliklerinden eğitim enerjisini tahmin eder; yalnız sentetik A ve P bloklarıyla kalibre edilir. `check` IMDB (C) ile karşılaştırır, `lock` tahmini Yelp ölçümünden önce kilitler, `score` ölçülenle kıyaslar.
6. `src/analyze.py`: tabloları, eşleştirilmiş farkları ve %95 güven aralıklarını üretir. `src/figures.py` şekilleri `figures/` klasörüne yazar.
7. `src/ext.py` ve `src/ext_all.py`: ön-kayıtlı ek bloklar (PROTOKOL Ek 8): W (pencereli çıkarım) ve M (3 epoch). Sonuçlar `results/runs_ext.jsonl` dosyasına, ana veriden ayrı yazılır. `src/chain.py` ana koşuları, tahmin kilidini, D ve ek blokları sırayla zincirler.
8. `src/stats_extra.py`: makaledeki A/P, D (Yelp) ve W/M sayılarını üretir. `src/albert_profile.py`: ALBERT ile BERT'in çekirdek düzeyinde profili (`results/albert_profile.txt`; ölçüm protokolünün dışında bir tanı).
9. `src/pack.py`: teslim ZIP'ini `teslim/` klasörüne üretir (sanal ortam, ham veri ve yedekler hariç).

Protokol ölçümlerden önce sabitlendi ve sonradan yapılan her değişiklik gerekçesiyle `PROTOKOL.md` eklerinde kayıtlı. Ölçümden çıkarılan koşular silinmedi, `results/excluded/` klasöründe duruyor.

## Rapor
- `report/latex/main.tex`: IEEE konferans biçiminde makale. Derleme: `tectonic main.tex`.
- `report/literatur_notlari.md`: kaynaklardan doğrulanan notlar.
