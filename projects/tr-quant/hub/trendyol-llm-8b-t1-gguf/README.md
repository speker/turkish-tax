---
license: apache-2.0
language:
- tr
- tur
- en
library_name: gguf
base_model: Trendyol/Trendyol-LLM-8B-T1
base_model_relation: quantized
datasets:
- wikimedia/wikipedia
- openlanguagedata/flores_plus
tags:
- gguf
- llama.cpp
- turkish
- imatrix
pipeline_tag: text-generation
---

# Trendyol-LLM-8B-T1 GGUF, Turkish importance matrix

GGUF quantizations of [Trendyol/Trendyol-LLM-8B-T1](https://huggingface.co/Trendyol/Trendyol-LLM-8B-T1) (revision `1aeda72`), made with llama.cpp b12116 (`5851a8e`). All files except Q8_0 use an importance matrix computed on Turkish Wikipedia text. The base model is licensed Apache-2.0; these files were converted to GGUF and quantized.

## Files

KL divergence against the BF16 GGUF on 562 parallel FLORES+ documents (the 2,009 dev and devtest sentences grouped by source URL), each document scored in full in Turkish and in English:

| File | Size (GB) | KLD vs BF16, Turkish | KLD vs BF16, English | Same top token, Turkish |
|---|---|---|---|---|
| Q8_0.gguf | 8.71 | 0.0012 | 0.0009 | 98.0% |
| Q6_K-tr.gguf | 6.73 | 0.0039 | 0.0030 | 96.5% |
| Q5_K_M-tr.gguf | 5.85 | 0.0070 | 0.0055 | 95.5% |
| Q4_K_M-tr.gguf | 5.03 | 0.0201 | 0.0154 | 92.5% |
| IQ4_XS-tr.gguf | 4.56 | 0.0273 | 0.0203 | 91.5% |
| IQ3_M-tr.gguf | 3.90 | 0.1203 | 0.1189 | 83.3% |
| Q4_K_M, no importance matrix (reference, not uploaded) | 5.03 | 0.0358 | 0.0257 | 90.1% |

`imatrix_tr.gguf` is the importance matrix itself: activation statistics collected on 200 chunks of Turkish Wikipedia text; it contains no text. Example: `llama-server -m Q4_K_M-tr.gguf` (made and measured with llama.cpp b12116). Before upload, local file paths in the imatrix metadata were cut to file names and `general.name` was set; tensor data is byte-identical to the measured files (`clean_meta.jsonl` in the GitHub repository lists the SHA-256 of each file's tensors).

## Conversion notes

- The embedding table has 151,936 rows and the tokenizer 151,669 tokens (151,643 BPE entries plus 26 added special tokens); llama.cpp fills the 267 extra rows with `[PADn]` tokens. All 151,669 tokenizer ids match the GGUF vocabulary.
- Calibration: 200 chunks of 512 tokens from Turkish Wikipedia (`wikimedia/wikipedia` 20231101.tr).
- Across four calibration samples (seed 42, used for the uploaded files, and seeds 1, 2 and 3), a Turkish importance matrix gave 8.45% lower mean Turkish KL divergence at Q4_K_M than an English one (0.01998 against 0.02182), lower in each of the four samples (by 8.1% to 9.0%). On English text it was 3.0% higher, in each of the four samples. On Turkish text the four sample means differ by 0.7% with the Turkish matrix and 1.2% with the English one (range over mean); the uploaded matrix (seed 42) gave the highest of the four Turkish means (0.02005), 0.4% above their average.
- At IQ3_M, the Turkish importance matrix gave 38% more English KL divergence than the English one (0.1226 against 0.0889, means of the four calibration samples; 33% to 43% per sample) and 5.5% more Turkish KL divergence. At IQ4_XS it gave 11% lower Turkish and 3.3% higher English KL divergence. Each of these directions held in all four samples. On Turkish-Gemma-9b-T1, the Turkish matrix lowered KL divergence at IQ3_M in both languages, by 3.9% in Turkish and 2.6% in English. English-matrix files were measured (see the dataset) but are not uploaded.

## Limitations

- KL divergence measures distance from the BF16 model on text not used for calibration, not task accuracy.
- FLORES+ may be in the base model's training data.

Measurements: [serkanpeker/turkish-tax](https://huggingface.co/datasets/serkanpeker/turkish-tax). Document-level values are in the dataset table `gguf_kld_doc`, the earlier llama-perplexity values in `gguf_kld`. Scripts and raw logs: [speker/turkish-tax](https://github.com/speker/turkish-tax).

## Türkçe özet

Trendyol/Trendyol-LLM-8B-T1 modelinin llama.cpp için GGUF dosyaları. Q8_0 dışındaki dosyalar, Türkçe Vikipedi metninden hesaplanan önem matrisiyle (importance matrix, imatrix) kuantize edildi. Tablo, BF16'ya göre KL ıraksamasını 562 FLORES+ belgesinde gösteriyor. Her belge iki dilde de baştan sona puanlandı. Q4_K_M'de Türkçe önem matrisi, dört kalibrasyon örnekleminin ortalamasında Türkçe KL ıraksamasını İngilizce matrise göre %8,45 düşürdü (0,01998'e karşı 0,02182), İngilizce KL ıraksamasını %3,0 artırdı; iki fark da dört örneklemde aynı yönde. Türkçe metinde aynı matris dilinin dört örneklem ortalaması birbirinden en çok %1,2 farklı. Yüklenen matris (tohum 42) dört Türkçe ortalamanın en yükseğini verdi (0,02005). IQ3_M'de Türkçe matris İngilizce KL ıraksamasını ortalama %38 (örneklem başına %33–43), Türkçe KL ıraksamasını %5,5 artırdı. İngilizce matrisle üretilen dosyalar ölçüldü ancak yüklenmedi.
