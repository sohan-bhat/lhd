| 546 reproduced bugs | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|
| Bugs detected | 520 of 546 (95%) | 518 of 546 (95%) | 503 of 546 (92%) |
| Runs with the bug detected | 2,590 of 2,730 (95%) | 2,584 of 2,730 (95%) | 2,504 of 2,730 (92%) |
| False positives in healthy runs | 148 of 2,730 (5%) | 74 of 2,730 (3%) | 105 of 2,730 (4%) |
| Median detection epoch | 3 | 3 | 3 |
| Bugs detected in the first search | 244 of 253 (96%) | 242 of 253 (96%) | 243 of 253 (96%) |
| Programs detected although the score was not lower | 39 of 51 (76%) | 39 of 51 (76%) | 5 of 51 (10%) |

| Kind of bug | Bugs | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|---|
| Last activation | 122 | 112 | 110 | 110 |
| Loss | 86 | 81 | 81 | 84 |
| Input scale | 79 | 78 | 78 | 76 |
| Learning rate | 47 | 47 | 47 | 41 |
| Labels | 46 | 42 | 42 | 43 |
| Start weights | 34 | 34 | 34 | 31 |
| Training loop | 24 | 22 | 22 | 23 |
| Other | 23 | 23 | 23 | 23 |
| Optimizer | 21 | 21 | 21 | 20 |
| Hidden activation | 20 | 19 | 19 | 15 |
| Data order | 15 | 14 | 14 | 12 |
| Batch or epochs | 12 | 12 | 12 | 9 |
| Network | 9 | 9 | 9 | 9 |
| Dropout or normalization | 8 | 6 | 6 | 7 |

| Library | Bugs | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|---|
| Keras | 271 | 255 | 253 | 243 |
| TensorFlow | 176 | 170 | 170 | 171 |
| PyTorch | 91 | 88 | 88 | 82 |
| Other | 8 | 7 | 7 | 7 |
