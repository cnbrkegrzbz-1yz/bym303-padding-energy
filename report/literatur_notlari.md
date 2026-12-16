# Literatür notları (PDF'ler kaynaklar/ içinde; aşağıdakiler metinden doğrulandı)
- TopicBERT (Chaudhary 2020, 2010.16407): "süre, CO2 ve GPU belleği uzunlukla KARESEL büyür" der (Şekil 1). CO2 = sabit 0.07 kW x saat x 0.61, yani enerji ölçülmemiş. IMDB F1: BERT 0.931±0.002, DistilBERT 0.910±0.003. -> Bizim ana karşılaştırma noktamız.
- Wang 2023 (2311.10267, EMNLP Findings): enerji, padding dahil token sayısıyla doğrusal; dinamik padding; IMDB max uzunluk 128. Padding politikalarını karşılaştırmıyor.
- Nagarajan 2023 (BucketSampler, findings-emnlp.782): padding'i azaltır, 10.61x'e kadar hız (TokenDrop ile); DEĞİŞKEN grup boyutlu önceki batching yöntemlerinde doğruluk düşüşü raporlar (12-14 düzeltildi; bizde grup boyutu sabit); metin aramasında ölçülmüş enerji bulunmadı.
- Krell/Kosec (2107.02027): yaygın NLP verilerinde token'ların %50'sine kadarı padding; çözüm paketleme.
- Krupp 2026 (2610.39621): LLM prefill süre/enerjisinde doğrusal + karesel terim. Bizimki kodlayıcı + ince ayar + kısa uzunluk.
- Zoubeirou a Mayaki 2026 (2606.23546): BERT ince ayar enerjisi için hesap/bellek vekilleriyle ölçek yasası.
- CLEAR (2510.02810): bileşen düzeyinde çıkarım enerjisi; FLOP tek başına yetmez.
- Yang 2023 (2312.02741): nvidia-smi güç hatası çoğunlukla ±%5, orantısal; aynı GPU'da görevleri karşılaştırmak güvenilir. -> Ölçüm geçerliliği gerekçemiz.
- PIE-P (2512.12801): NVML yalnız GPU'yu kapsar, toplam enerjinin alt sınırı sayılır.
- FlashAttention (2205.14135): kesin attention, daha az bellek erişimi.
Henüz eklenecek: BERT, DistilBERT, RoBERTa, ALBERT, Transformer, IMDB (Maas 2011), Green AI (Schwartz), Strubell 2019.
