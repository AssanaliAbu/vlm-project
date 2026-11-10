Latency, NVIDIA A40, bs 1, 60 items (30 InfoVQA + 30 DocVQA val), 5 warm-ups, medians; git 199cebbfa99c16fcde466e55fd556cdc76570b8d

| Setting | Image tokens | ViT patches | Vision ms | TTFT ms | Vision share | Preprocess ms |
|---|---|---|---|---|---|---|
| stock-140 | 123 | 1107 | 32.0 | 105.4 | 30% | 19.2 |
| stock-280 | 266 | 2394 | 48.0 | 124.9 | 38% | 18.0 |
| stock-560 | 530 | 4770 | 114.0 | 227.5 | 50% | 24.0 |
| armA-6x6 | 123 | 4428 | 113.8 | 186.9 | 61% | 21.7 |
| hybrid | 123 | 5535 | 146.1 | 218.9 | 67% | 68.5 |
