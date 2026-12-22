# NAMO turn detector (VideoSDK)

Read only: no weights downloaded or run.

## Leads

- Exists, text-only end-of-turn classifier: confirmed, https://github.com/videosdk-live/NAMO-Turn-Detector-v1
- DistilBERT and mmBERT variants, ONNX: confirmed, `config.json` and file lists on Hugging Face.
- Licence: Apache-2.0 on the model repos (`LICENSE` file, "Copyright 2025 VideoSDK", and card metadata). The GitHub README says Apache 2.0 but the GitHub repo has no `LICENSE` file.
- Anonymous download: works for the model repos (`gated: false`, HEAD on `model_quant.onnx` returns 200).
- Training and test datasets named in the cards (`videosdk-live/Namo-Turn-Detector-v1-Train`, `-Test`): not publicly accessible (401).

## Repos

- `videosdk-live/Namo-Turn-Detector-v1-Multilingual`
- `videosdk-live/Namo-Turn-Detector-v1-<Language>`: English, Arabic, Bengali, Chinese, Danish, Dutch, Finnish, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Marathi, Norwegian, Polish, Portuguese, Russian, Spanish, Turkish, Ukrainian, Vietnamese

| variant | base | `model_quant.onnx` | `model.onnx` | tokenizer | max tokens |
|---|---|---|---|---|---|
| English (Hindi is the same size) | DistilBERT multilingual, 6 layers | 136 MB | 541 MB | 2.9 MB | 512 |
| Multilingual, 23 languages | mmBERT (ModernBERT, 22 layers) | 309 MB | 1.23 GB | 34 MB | 8192 |

## Input and output

From the model card example:

- Input: the utterance as one plain string, tokenized with `AutoTokenizer`; feed `input_ids` and `attention_mask`.
- Output: 2 logits; softmax; label 1 = end of turn, 0 = not.
- The card's example sentences keep punctuation and capitals. STT punctuation could drive the result, so test with it stripped.

## Claims not checked

- Accuracy: 91.5% English, 90.3% multilingual (self-reported, `verified: false`).
- Latency: under 11 ms English, under 29 ms multilingual (cards; hardware not checked).
