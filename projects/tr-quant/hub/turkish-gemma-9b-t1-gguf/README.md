---
license: gemma
language:
- tr
- tur
- en
library_name: gguf
base_model: ytu-ce-cosmos/Turkish-Gemma-9b-T1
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

# Turkish-Gemma-9b-T1 GGUF, Turkish importance matrix

GGUF quantizations of [ytu-ce-cosmos/Turkish-Gemma-9b-T1](https://huggingface.co/ytu-ce-cosmos/Turkish-Gemma-9b-T1) (revision `bc2e306`), made with llama.cpp b12116 (`5851a8e`). All files except Q8_0 use an importance matrix computed on Turkish Wikipedia text.

These files are modified versions of the original model weights: they were converted to GGUF and quantized. Gemma is provided under and subject to the Gemma Terms of Use found at [ai.google.dev/gemma/terms](https://ai.google.dev/gemma/terms). Use of these files is subject to the use restrictions in Section 3.2 of those terms, including the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). The `NOTICE` file in this repository carries the required notice, and a copy of the Gemma Terms of Use is included as `LICENSE`.

## Files

KL divergence against the BF16 GGUF on 562 parallel FLORES+ documents (the 2,009 dev and devtest sentences grouped by source URL), each document scored in full in Turkish and in English:

| File | Size (GB) | KLD vs BF16, Turkish | KLD vs BF16, English | Same top token, Turkish |
|---|---|---|---|---|
| Q8_0.gguf | 9.83 | 0.0014 | 0.0009 | 98.5% |
| Q6_K-tr.gguf | 7.59 | 0.0049 | 0.0032 | 97.1% |
| Q5_K_M-tr.gguf | 6.65 | 0.0108 | 0.0070 | 95.7% |
| Q4_K_M-tr.gguf | 5.76 | 0.0346 | 0.0227 | 92.4% |
| IQ4_XS-tr.gguf | 5.18 | 0.0500 | 0.0343 | 90.9% |
| IQ3_M-tr.gguf | 4.49 | 0.1211 | 0.0807 | 86.2% |
| Q4_K_M, no importance matrix (reference, not uploaded) | 5.76 | 0.0515 | 0.0345 | 90.7% |

`imatrix_tr.gguf` is the importance matrix itself: activation statistics collected on 200 chunks of Turkish Wikipedia text; it contains no text. Example: `llama-server -m Q4_K_M-tr.gguf` (made and measured with llama.cpp b12116). Before upload, local file paths in the imatrix metadata were cut to file names and `general.name` was set; tensor data is byte-identical to the measured files (`clean_meta.jsonl` in the GitHub repository lists the SHA-256 of each file's tensors).

## Conversion notes

- The base repository has no `tokenizer.model`; the Gemma 2 SentencePiece model from `unsloth/gemma-2-9b` (revision `9145841`) was used for conversion. The GGUF vocabulary was checked against the base `tokenizer.json`: all 256,000 ids match, 31 of them differing only in notation (`▁` against a space, `<0x09>` against a tab). Ids 7 and 8 are the model's reasoning markers `<think>` and `</think>`; they are in the GGUF vocabulary.
- Calibration: 200 chunks of 512 tokens from Turkish Wikipedia (`wikimedia/wikipedia` 20231101.tr), articles disjoint from the Wikipedia evaluation text.
- Across four calibration samples (seed 42, used for the uploaded files, and seeds 1, 2 and 3), a Turkish importance matrix gave 1.8% lower mean Turkish KL divergence at Q4_K_M than an English one (0.03433 against 0.03496), lower in each of the four samples. On English text it was 1.6% lower, in three of the four samples. On Turkish text the four sample means differ by 1.4% with the Turkish matrix and 1.1% with the English one (range over mean). The uploaded Q4_K_M-tr file has 33% lower Turkish KL divergence than Q4_K_M without an importance matrix (0.0346 against 0.0515).

## Limitations

- KL divergence measures distance from the BF16 model on text not used for calibration, not task accuracy.
- Turkish text shows 1.46 to 1.55 times the per-token KL divergence of English for every uploaded file.
- FLORES+ may be in the base model's training data.

Measurements: [serkanpeker/turkish-tax](https://huggingface.co/datasets/serkanpeker/turkish-tax). Document-level values are in the dataset table `gguf_kld_doc`, the earlier llama-perplexity values in `gguf_kld`. Scripts and raw logs: [speker/turkish-tax](https://github.com/speker/turkish-tax).

## Türkçe özet

ytu-ce-cosmos/Turkish-Gemma-9b-T1 modelinin llama.cpp için GGUF dosyaları. Q8_0 dışındaki dosyalar, Türkçe Vikipedi metninden hesaplanan önem matrisiyle (importance matrix, imatrix) kuantize edildi. Tablo, BF16'ya göre KL ıraksamasını 562 FLORES+ belgesinde gösteriyor. Her belge iki dilde de baştan sona puanlandı. Dört kalibrasyon örnekleminde Türkçe önem matrisi, Q4_K_M'de Türkçe KL ıraksamasını İngilizce matrise göre %1,8 düşürdü (0,03433'e karşı 0,03496); fark dört örneklemin dördünde de aynı yönde. Yüklenen Q4_K_M-tr, matrissiz Q4_K_M'den %33 daha düşük Türkçe KL ıraksaması veriyor. Dosyalar, Gemma Terms of Use (Gemma Kullanım Şartları) ve Gemma Prohibited Use Policy kapsamındaki kullanım kısıtlamalarına tabidir; şartların bir kopyası `LICENSE` dosyasında yer alıyor.
