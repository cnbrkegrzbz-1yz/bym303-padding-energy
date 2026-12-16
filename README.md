# Doldurma Politikası ve Dizi Uzunluğunun GPU Enerjisine Etkisi

BYM303 Algoritma Analizi dönem projesi, konu 3 (NLP/Transformer, IMDB).
DistilBERT, ALBERT, BERT ve RoBERTa'nın ince ayarında süre, RAM/VRAM, GPU ve CPU enerjisi ile doğruluk/F1, eğitim ve çıkarım için ayrı ayrı ölçülür.

**Grup:** 240609043 Baran Kemal Kılıç, 240609009 İrem Serra Onmaz, 240609014 Süleyman Canberk Eğriboz, 240609050 Nihat Güney
Yazılım Mühendisliği (Türkçe), Doğa Bilimleri Fakültesi, İstanbul Sağlık ve Teknoloji Üniversitesi

**Depo:** https://github.com/cnbrkegrzbz-1yz/bym303-padding-energy
**Makale:** `report/latex/main.pdf` (Türkçe), `report/latex/main_en.pdf` (İngilizce). English guide: `README_EN.md`.

## 1. Ortam
Ölçümlerin yapıldığı ortam:
- Intel Core i7-13650HX, 32 GB RAM, NVIDIA RTX 4050 Laptop 6 GB, Windows 11
- Python 3.11.8, PyTorch 2.11.0 (CUDA 12.8), Transformers 5.27.1, NVIDIA sürücüsü 621.01

Gereksinimler:
- **Analizi yeniden hesaplamak** (Bölüm 3) için GPU gerekmez; Python ve paketler yeterlidir.
- **Deneyleri yeniden koşmak** (Bölüm 4) için NVML destekli bir NVIDIA GPU (en az 6 GB) ve CUDA 12.8 ile uyumlu sürücü gerekir. Çekirdek sabitleme (`src/pinned.py`) Windows'a özgüdür ve çekirdek numaraları i7-13650HX'e göre yazılmıştır (`P_CORES`, `E_CORES`); başka işlemcide bu iki satır düzenlenmelidir.

## 2. Kurulum (sanal ortam)
Proje klasöründe, Python 3.11 ile:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

`requirements.txt` ölçümde kullanılan ortamın birebir paket listesidir (`pip freeze`). CUDA'lı PyTorch (`torch==2.11.0+cu128`) PyTorch'un kendi paket deposundan gelir; dosyanın ilk satırındaki `--extra-index-url` bunu sağlar. Linux/macOS'ta etkinleştirme komutu `source .venv/bin/activate` biçimindedir. Sanal ortam (`.venv/`) depoya konmaz, bu komutlarla yeniden kurulur.

## 3. Sonuçları yeniden hesaplama (GPU gerekmez)
Ham ölçümler depoda olduğu için makaledeki bütün tablo, şekil ve sayılar doğrudan yeniden üretilebilir:

```
python src/analyze.py          # tablolar, eşleştirilmiş farklar, %95 güven aralıkları
python src/stats_extra.py      # A/P, D (Yelp) ve W/M blok sayıları
python src/figures.py          # şekiller -> figures/ (İngilizce: FIG_LANG=en)
python src/predict.py score    # kilitli Yelp tahmininin ölçümle karşılaştırması
```

Bu dört komut, depodan temiz bir kopyada denenmiştir ve hatasız çalışır; `predict.py score` çıktısı `results/predict_score.txt` ile aynıdır. CPU enerjisi, `results/cpu_log/` içindeki güç kayıtlarından hesaplanır.

## 4. Deneyleri baştan koşma
### 4.1 Veri
- **IMDB:** https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz arşivini indirip `data/` klasörüne açın; sonuç `data/aclImdb/train` ve `data/aclImdb/test` olmalıdır.
- **Yelp Polarity:** `src/prepare_yelp.py` Hugging Face'ten (`fancyzhx/yelp_polarity`) kendisi indirir.
- **Modeller ve tokenizer'lar** (`distilbert-base-uncased`, `albert-base-v2`, `bert-base-uncased`, `roberta-base`) ilk kullanımda Hugging Face'ten otomatik indirilir; internet bağlantısı gerekir.

`data/` klasörü depoya konmaz (veri lisansı ve boyut nedeniyle); aşağıdaki adımlarla yeniden oluşur.

### 4.2 CPU enerji kaydı (isteğe bağlı)
CPU paket enerjisi, ölçüm sırasında LibreHardwareMonitor ile yaklaşık 2 saniyede bir yazılan CSV kaydından hesaplanır. Kayıt `%USERPROFILE%\IsiKayit\kayitlar\kayit_*.csv` (veya `results/cpu_log/`) altında, `;` ayraçlı, `Zaman` ve `CPU_Guc_W` sütunlarıyla olmalıdır (`src/cpu_energy.py`). Kayıt yoksa GPU ölçümleri etkilenmez, yalnız CPU enerjisi boş kalır.

### 4.3 Koşu sırası
1. `python src/prepare_data.py`: IMDB'yi her tokenizer için bir kez token'lara çevirip önbelleğe alır; böylece tokenizasyon ölçüme girmez. Kesme, gruplar kurulurken yapılır.
2. `python src/prepare_yelp.py`: genelleme deneyi (D bloğu) için Yelp verisini hazırlar.
3. `python src/run_all.py`: ana matrisi (C, A, B blokları; 5 seed) çalıştırır. Her koşu `src/experiment.py` ile ayrı bir süreçte yürür, sonuç `results/runs.jsonl` dosyasına eklenir. Yarıda kalırsa aynı komut kaldığı yerden sürer. **Önemli:** betik, `results/runs.jsonl` içinde bulunan koşuları atlar. Baştan ölçmek için önce mevcut `results/runs.jsonl` ve `results/runs_ext.jsonl` dosyalarını başka bir yere taşıyın.
4. `src/pinned.py`: A, P ve D bloklarını hızlı (P) çekirdeklere sabitleyerek çalıştırır (PROTOKOL Ek 5). `run_all.py` bu bloklar için kendiliğinden `pinned.py p` çağırır. A, P ve D kayıtlarında `cpu_affinity` alanı yoktur; W ve M kayıtlarında vardır.
5. `python src/predict.py check|lock|score`: grup genişliklerinden eğitim enerjisini tahmin eder; yalnız sentetik A ve P bloklarıyla kalibre edilir. `check` IMDB (C) ile karşılaştırır, `lock` tahmini Yelp ölçümünden önce kilitler, `score` ölçülenle kıyaslar.
6. `python src/ext_all.py`: ön-kayıtlı ek bloklar (PROTOKOL Ek 8): W (pencereli çıkarım) ve M (3 epoch); sonuçlar `results/runs_ext.jsonl` dosyasına, ana veriden ayrı yazılır. `src/chain.py` bütün adımları (ana koşular, tahmin kilidi, D, ek bloklar) sırayla zincirler.
7. `python src/albert_profile.py`: ALBERT ile BERT'in çekirdek düzeyinde profili (`results/albert_profile.txt`; ölçüm protokolünün dışında bir tanı).
8. Bölüm 3'teki analiz komutları.

**Süre:** 367 koşunun ölçülen kısmı toplam 19,6 saattir; GPU'nun 60 °C'ye soğuması, ısınma adımları ve model yükleme ile birlikte yaklaşık 30 saat sürer. Ölçüm sırasında dizüstü bilgisayar prize takılı ve üretici güç modu "Turbo/Performans" olmalıdır; GPU güç sınırı 130 W'ın altına düşen koşular otomatik reddedilir (PROTOKOL Ek 6).

## 5. Klasörler
| Yol | İçerik |
|---|---|
| `src/` | Deney, analiz, şekil ve tahmin kodu |
| `results/runs.jsonl`, `results/runs_ext.jsonl` | Ham ölçümler (koşu başına bir JSON satırı) |
| `results/excluded/` | Analizden çıkarılan koşular (silinmedi; gerekçeleri PROTOKOL'de) |
| `results/cpu_log/` | CPU güç kayıtları |
| `results/yelp_tahmin.json`, `.sha256` | Yelp'ten önce kilitlenen tahmin ve özeti |
| `figures/` | Makale şekilleri (PDF/PNG, Türkçe ve `_en` İngilizce) |
| `report/latex/` | Makale kaynakları ve PDF'leri (Türkçe, İngilizce) |
| `PROTOKOL.md` | Ölçümlerden önce sabitlenen deney protokolü ve gerekçeli ekleri |
| `src/pack.py` | Teslim ZIP'ini `teslim/` klasörüne üretir |

Protokol ölçümlerden önce sabitlendi ve sonradan yapılan her değişiklik gerekçesiyle `PROTOKOL.md` eklerinde kayıtlıdır.

## 6. Makaleyi derleme
`report/latex/` klasöründe `tectonic main.tex` (İngilizce: `tectonic main_en.tex`). Tectonic eksik LaTeX paketlerini kendisi indirir. Overleaf'te de derlenebilir (derleyici: XeLaTeX; `figures/` klasörünü yanına koyun).
- `report/literatur_notlari.md`: kaynaklardan doğrulanan notlar.

## Beyan
Deney protokolünün, kodun, istatistiksel analizin ve metin taslağının hazırlanmasında yapay zekâ asistanından (Anthropic Claude) yararlanılmıştır. Bütün ölçümler yazarların donanımında yapılmıştır.
