# Deney protokolü (ölçümlerden ÖNCE sabitlendi, 2026-12-13)
Ana soru: Kodlayıcı Transformer'larda doldurma politikası, uzunluk ve veri boyutu ölçülen GPU enerjisini nasıl belirler?

## Sabitler
- Veri: IMDB 25k eğitim / 25k test. Alt kümeler iç içe ve sınıf dengeli, her seed'de tüm modeller için aynı.
- AdamW, lr 2e-5, weight decay 0.01, %10 ısınma + doğrusal azalma, 1 epoch, grad clip 1.0, bf16. Modele özel ayar YOK; test sonucu seçim için kullanılmaz.
- Attention: SDPA memory-efficient çekirdeği zorunlu; "eager" yalnız A'da BERT için.
- 5 seed (0-4). Seed dış döngü, seed içinde blok sırası rastgele. Her koşu ayrı süreç.
- VRAM sınırı %90: taşma sessizce paylaşımlı belleğe geçmek yerine hata verir.

## Ölçüm
- Enerji: NVML toplam enerji sayacı (yalnız GPU), 10 Hz güç örneklemesiyle çapraz kontrol. Brüt ve boşta-güç düşülmüş.
- Süre: ölçüm sınırlarında cuda.synchronize. RAM: 10 Hz süreç RSS tepe. VRAM: ayrılan ve rezerve tepe.
- Her koşu öncesi GPU <= 60 C (en çok 180 sn bekleme), 5 sn boşta güç, ölçülmeyen ısınma adımları. Tokenizasyon ölçüme dahil değil.

## Bloklar
- C politika: BERT, DistilBERT x {sabit, dinamik, gruplu}, L=512, n=25k; ayrıca BERT dinamik L={128,256}. Batch 16.
- A uzunluk: 4 model SDPA + BERT eager x L={64,128,256,384,512}; eğitim ve çıkarım en az 30'ar sn. Batch 8, sentetik token.
- B veri boyutu: 4 model x n={2500,5000,10000,25000}, L=256 sabit doldurma. Batch 16.

## Önceden belirlenen beklenti ve ölçütler
- H1: Enerji, doldurulmuş token sayısıyla orantılıdır; gruplama kazandırır, batch 16'da dinamik doldurma az kazandırır.
- H2: E(L)=a+bL+cL^2; SDPA'da L<=512 için karesel pay küçüktür. Eager'da VRAM'in karesel payı belirgindir.
- H3: n ile süre ve enerji doğrusal, tepe VRAM sabittir.
- "Eşit başarı": eşleştirilmiş seed farkının %95 güven aralığı tümüyle +-0.5 doğruluk puanı içindeyse. Değilse "eşit" denmez.

## Ek 1 (2026-12-13 17:58, C bloğunun ilk 3 koşusu sırasında; bu koşuların özet sonucu görülmüştü)
CPU paket enerjisi eklendi: LibreHardwareMonitor kaydı (~2 sn) ile koşu zaman aralıkları eşleştirilir. Yalnız zaman damgası eklendi; eğitim/ölçüm akışı değişmedi. Damgasız ilk koşular sonda yeniden yapılacak. Kapsam: GPU + CPU paketi; RAM, ekran, fan ve adaptör kaybı hariç. CPU değeri arka plan işlerini de içerir.

## Ek 2 (2026-12-13 18:25)
18:12:36'da ekran zaman aşımı modern beklemeyi tetikledi (Kernel-Power 506) ve GPU güç sınırı 55 W'a düştü. Koşular durduruldu; ilk 4 kayıt (3'ü zaman damgasız, 1'i 55 W'tan etkilenmiş) results/excluded altında saklandı ve analize GİRMEYECEK, hepsi yeniden koşulacak. Yeni kural, sonuçtan bağımsız: ölçüm sırasında sınır 60 W altına inen ya da prizsiz koşu reddedilir ve tekrarlanır (rejected.jsonl).

## Ek 3 (2026-12-13 ~19:05; yalnız seed 0'ın ilk C koşuları görülmüştü; Fable denetiminden sonra kesinleşti)
C, A, B blokları değişmez. Eklenenler:
1. **P bloğu:** BERT ve DistilBERT, A ile aynı sentetik ölçüm, batch 16, 5 uzunluk x 5 seed. Batch 8 ve 16 ile E_adım = s + B(a + bL + cL^2) kurulur.
2. **D bloğu (Yelp Review Polarity):** 25k eğitim + 25k test (sabit seed), BERT ve DistilBERT x {sabit, dinamik, gruplu}, L=512, batch 16, 5 seed.
3. **Kilitli tahmin:** Yelp eğitimine BAŞLAMADAN önce, gerçek batch genişliklerinden tahmini joule'ler dosyaya yazılır ve özeti (sha256) kaydedilir. Başarı eşiği: her hücrede hata <= %10, gruplama kazancında hata <= 3 puan. Karşılaştırma modelleri: yalnız token sayısı; sabit güç x süre.
Vazgeçilen: ayrı batch enerjisi bloğu (havuz boyu batch ile değiştiği için etki karışıyordu); doldurma-batch ilişkisi yalnız hesapla verilir.
Öncelik: 18 Aralık için C/A/B; D yetişmezse konferans sürümüne kalır.

## Ek 4 (2026-12-14 17:17; A'nın seed 0 ve 1 sonuçları GÖRÜLMÜŞTÜ, seed 2-4 görülmemişti)
A bloğu seed 1'de kısa dizilerin (L=64/128) çoğu seed 0'dan belirgin yavaş çıktı ve GPU boşta bekledi. Kullanıcı o gün tarayıcıda 4-5 sekmede video izlediğini bildirdi; nedensellik kanıtlanmış değildir. Karar:
1. Ana koşular (C/A/B) planlandığı gibi biter. Sonra A'nın TAMAMI (25 hücre x 5 seed) bilgisayar kullanılmazken yeniden ölçülür. Tek tek koşu seçilmez.
2. Ana analiz ikinci ölçümü kullanır, sonucu ne olursa olsun. İlk ölçüm results/excluded/A_ilk_olcum.jsonl içinde saklanır ve makalede iki ölçüm birlikte açıklanır.
3. P bloğu aynı koşullarda, A ile seed seed dönüşümlü ölçülür.
4. Son klavye/fare girdisinden geçen süre 30 sn'de bir kaydedilir (results/cpu_log/bosta.csv). Koşu reddetme kuralı değişmez (güç sınırı, priz).

## Ek 5 (2026-12-14 18:28; A'nın 60 koşusu ve aşağıdaki teşhis GÖRÜLMÜŞTÜ; yeniden ölçüm başlamamıştı)
Teşhis (results/teshis/cekirdek.jsonl; BERT SDPA, batch 8, L=64, eğitim, ms/örnek ve J/örnek): hızlı (P) çekirdekler 6,58/0,398 ve 6,53/0,397; yavaş (E) çekirdekler 12,15/0,527; Windows varsayılanı bir kez 6,30/0,391, bir kez 12,07/0,527. Yani L=64'teki iki kümeli sonuç Windows'un süreci E çekirdeklerine koymasıyla yeniden üretildi. L=512'de fark yok (25,28'e karşı 25,38 ms). Ek 4'teki video açıklaması gerekli değildir.
1. A, P ve D blokları `src/pinned.py p` ile ölçülür: arka plan kısıtlaması kapalı, süreç 6 P çekirdeğine (mantıksal 0-11) sabit. experiment.py değişmedi; sistem güç ayarı değişmedi.
2. C ve B Windows varsayılanıyla tamamlanır (yarısı böyle ölçüldü). CPU enerjileri bu yüzden daha gürültülüdür; makalede belirtilir.
3. Ek 4 madde 1'den sapma: A'nın ilk ölçümünün kalan 65 koşusu yapılmaz, çünkü A zaten baştan ölçülecektir. Var olan 60 koşu saklanır ve açıklanır.

## Ek 6 (2026-12-15 17:15; bugünkü 25 koşunun süre/enerji değerleri önceki seed'lerle karşılaştırılarak GÖRÜLMÜŞTÜ)
Bilgisayar 15.12 sabahından itibaren Armoury Crate "Silent" modundaydı (8-14.12 boyunca bütün koşular "Turbo"; IsiKayit Guc_Modu sütunu). Silent GPU güç sınırını 140 W'tan 100 W'a indiriyor; reddetme eşiği 100 W olduğu için 25 koşu (B seed 3: 11, C seed 4: 8, B seed 4: 6) geçerli sayıldı. Bu koşularda eğitim süresi +%25-40, GPU enerjisi +%10-15; doğruluk aynı.
1. Bu 25 koşu results/excluded/silent_20261215.jsonl'e taşındı (silinmedi) ve Turbo'da yeniden koşulur. Hariç tutma kuralı sonuca değil güç sınırına dayanır: aynı gün sınırı < 130 W olan bütün koşular.
2. Reddetme eşiği 100 W'tan 130 W'a çıkarıldı (run_all.py MIN_LIMIT_W). Normal sınır 140 W'tır; önceki geçerli koşularda en düşük değer 127,6 W'lık tek bir koşudur (C bert 512 fixed seed 0, 12-13), enerjisi diğer seed'lerle aynı olduğu için tutuldu ve makalede belirtilir.
3. Koşu başlatmadan önce güç modu Turbo olarak doğrulanır.
Düzeltme (15.12 ~19:40, Fable denetimi 3): madde 2'deki "127,6 W" yanlış; bu değer reddedilen bir DistilBERT koşusuna (C dinamik seed 4) aittir. Tutulan koşunun (C bert 512 sabit seed 0) en düşük sınırı 128,3 W'tır. Kuralın istisnasız uygulanması için bu koşu da ana koşular bittikten sonra yeniden koşulabilir; karar ve sonuç burada kaydedilecektir.

## Sapmalar ve bilinen kusurlar
- Protokol "seed dış döngü" diyordu; run_all.py ilk başlatmada blokları dış döngü yaptı. Bir sonraki başlatmada seed dış döngüye alınacak; değişim anı progress.log'dan raporlanır.
- B/C çıkarım VRAM'i AdamW durumunu içeriyor (zamanlayıcı referansı); analizde 8 bayt x parametre düşülür. Enerji etkilenmez.
- B'de RAM tüm veri seti yüklendiği için n'ye duyarsızdır; "RAM n'den bağımsız" sonucu ÇIKARILMAYACAK.
- Güç sınırı eşiği 60 W'tan 100 W'a çıkarılır (sonraki başlatma); önceki koşular analizde ayrıca denetlenir.
- Boşta güç model yüklendikten hemen sonra ölçüldüğünden brüt enerji ana ölçüttür.

Karar (15.12 ~21:45, Canberk onayı): 128,3 W'lık koşu (C bert 512 sabit seed 0) yeniden koşulacak. `src/rerun_128w.py` gece zinciri bittikten sonra kaydı `results/excluded/kept_128w.jsonl`'e taşır (yedek `yedek/runs_before_128w_rerun.jsonl`) ve `run_all.py C` ile C'nin geri kalanı gibi sabitlemesiz yeniden ölçer. Böylece 130 W kuralı istisnasız uygulanmış olur.

## Ek 7 (2026-12-15 21:50; D bloğu ve kilit sonuçlarından ÖNCE)
Kalan adımlar `src/chain.py` ile otomatik ve sırayla yürütülür (night.py -> 128 W tekrarı -> `predict.py check` -> `predict.py lock` -> D). Tahmin modeli Ek'lerde kaydedildiği gibidir; IMDB kontrolünün sonucu kilitten önce görülmeyecek ve modele uyarlanmayacaktır. Kısmi A/P verisiyle yapılan bir duman testinde (A 25/125, P 9/50) IMDB'de gruplama kazancı 3,6-3,8 puan fazla tahmin edildi; bu bilgi modeli değiştirmek için kullanılmadı.

## Ek 8 (2026-12-15 23:40; W ve M bloklarının hiçbir sonucu görülmeden ÖNCE)
Amaç: iki zayıflığı kapatmak. (i) Gruplu çıkarım bütün test kümesini sıralıyor (yalnız çevrimdışı). (ii) Doğruluk eşdeğerliği tek epoch'a dayanıyor.
Kod: `src/ext.py` (experiment.py değiştirilmedi; onun Meter, TokenData, forward, make_batches, optimizer_for, warm_up, settle işlevleri kullanılır), sürücü `src/ext_all.py`, kayıt `results/runs_ext.jsonl` (ana runs.jsonl'den ayrı). P çekirdeklerine sabit, bf16 autocast, SDPA bellek-verimli çekirdek, aynı 130 W reddetme kuralı. D bloğundan sonra `chain.py` ile koşulur.
- **W bloğu (pencereli çıkarım):** IMDB test (25.000), L=512, grup 32, BERT ve DistilBERT, ön-eğitilmiş ağırlık (ince ayarsız; ağırlık işi değiştirmez, doğruluk raporlanmaz). Politikalar: fixed; wK = rastgele sırayı K'lık ardışık pencerelere bölüp pencere içinde uzunluğa göre sıralama, K ∈ {32, 256, 1024, 4096, 25000} (w32 = dinamik, w25000 = C'deki tam sıralama). 3 seed (sıra: rng(7+seed)). Toplam 36 koşu.
  Hipotez W: çıkarım enerjisi işlenen (dolgulu) token sayısını izler; CPU tarafında hesaplanan token azalması w256 %43,5, w1024 %47,6, w4096 %48,7, w25000 %49,0 (seed 0; bu hesap GPU ölçümü değildir, ölçümden önce yapıldı). Birincil çıktı: her K için fixed'e göre enerji değişimi (%95 GA, seed eşli). Ölçüt: w256'nın kazancı tam sıralamanın kazancının en az %80'i ise "çevrimiçi kullanımda da büyük ölçüde korunur" denir.
- **M bloğu (3 epoch):** BERT, L=512, batch 16, n=25.000, lr 2e-5, ısınma %10 + doğrusal azalma bütün epoch'lara yayılmış; her epoch'ta partiler yeniden çekilir. fixed ve bucket, 3 seed (0-2). Değerlendirme C ile aynı. Toplam 6 koşu.
  Birincil çıktı: bucket − fixed doğruluk farkı (puan, seed eşli %95 GA) ve eğitim enerjisi değişimi. Eşdeğerlik sınırı yine ±0,5 puan; 3 seed ile GA geniş olabilir, bu durumda "eşdeğerlik gösterilemedi" yazılır.
- Ön test: her iki blok için 320 örneklik, kaydedilmeyen birer duman koşusu.

## Ek 9 (2026-12-16, bütün ölçümler bittikten SONRA; kayıt amaçlı)
- 128 W koşusu (C, BERT, 512, sabit, seed 0) 16.12 05:13'te yeniden koşuldu; eski kayıt `results/excluded/kept_128w.jsonl`. Böylece 130 W kuralı istisnasız uygulandı.
- Kilitli tahmin (sha256 `results/yelp_tahmin.sha256`) 05:13'te D'den önce kilitlendi; sonuç `results/predict_score.txt`: hücre hataları ≤ %6,1 (ölçüt sağlandı); gruplama kazancı farkı DistilBERT 2,8 puan (sağlandı), BERT 3,03 puan (ölçüt kaçırıldı). Model kilitten sonra değiştirilmedi.
- W ölçütü (w256 kazancı ≥ tam sıralamanın %80'i): sağlandı (%88,5 / %88,2). M: doğruluk farkı −0,09 puan, GA [−0,25, +0,08] → eşdeğer.
- ALBERT tanısı (`src/albert_profile.py`, `results/albert_profile.txt`) sonuçlar görüldükten sonra yapılan, protokol dışı bir açıklayıcı denemedir: yalnız adım süresi ve çekirdek dağılımı ölçülür, enerji ve doğruluk ölçülmez; ana sonuçları değiştirmez.

## Ek 10 (2026-12-16, teslimden önce; yalnız yeniden üretilebilirlik)
- `requirements.txt` başına `--extra-index-url https://download.pytorch.org/whl/cu128` eklendi (CUDA'lı torch kurulabilsin diye). Paket sürümleri değişmedi.
- `src/cpu_energy.py`: güç kaydı klasörü `C:/Users/Asus/...` yerine `Path.home()`, dosya deseni `kayit_202612*.csv` yerine `kayit_*.csv`. `analyze.py` çıktısı değişiklikten önce ve sonra birebir aynı.
- README (TR/EN) kurulum, veri indirme, analiz ve tam koşum adımlarıyla yeniden yazıldı. Ölçüm, analiz ve sonuçlar değişmedi.
