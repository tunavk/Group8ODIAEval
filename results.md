# Native Odia training - Group 8 - Sentiment Analysis (binary: negative / positive)

| Item | Value |
|---|---|
| Model | `ai4bharat/IndicBERTv2-MLM-only` (fresh pretrained weights; commit `8598f13fe52443bc3fc054fcd665944560145b5c`) |
| Group / task | 8 / Sentiment Analysis (binary: negative / positive) |
| Batch size / learning rate / epochs | 16 / 2e-05 / 8 (best epoch chosen on validation) |
| Warmup / weight decay / max length / precision | 0.1 / 0.01 / 128 / fp32 |
| Training seeds / split seed | [42, 43, 44, 45, 46] / 42 |
| Train | 753 rows: {'negative': 351, 'positive': 402} |
| Validation (from the train file) | 134 rows: {'negative': 63, 'positive': 71} |
| Test (unchanged) | 255 rows: {'negative': 107, 'positive': 148} |
| Selected seed (by validation accuracy) | 44 (val acc 0.7910, best epoch 7) |
| **Test accuracy (selected seed)** | **90.98%** (95% CI 87.45-94.51) |
| Test macro-F1 / F1 positive | 0.9073 / 0.9226 |
| Majority-class baseline on test | 58.04% |
| Test accuracy across all seeds | mean 91.45%, std 1.05, range 90.59-92.94% |

## Per seed

| Seed | Best epoch | Val acc | Test acc |
|---|---|---|---|
| 42 | 4 | 0.7836 | 90.59% |
| 43 | 3 | 0.7761 | 92.16% |
| 44 (selected) | 7 | 0.7910 | 90.98% |
| 45 | 6 | 0.7910 | 92.94% |
| 46 | 5 | 0.7836 | 90.59% |

## Data notes

- Train rows sharing a source comment (same comment id, different sentence) with a test row: 10 (dropped: 0).
- 85 of the 98 test videos also appear in the training file.
- Exact id/text overlap between train and test: none (the script stops if any is found).
