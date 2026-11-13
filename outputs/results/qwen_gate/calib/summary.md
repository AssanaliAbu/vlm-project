Qwen2.5-VL-7B, DocVQA located questions; attention: gen, layer 23 of 28; crop covers 25% of the image; git 52343a3d2e9317947e1c6ab3bb2bedd79824369e

## split test (n=125); row AUROC 0.948, cell AUROC 0.910 (0.5 = chance)

| Setting | ANLS | vs low (paired, 95% CI) | Share of the low -> full gap | Token ratio | Answer cells inside the crop |
|---|---|---|---|---|---|
| low | 0.872 | +0.000 [+0.000, +0.000] |  | 0.26 |  |
| full | 0.915 | +0.043 [+0.008, +0.083] |  | 1.00 |  |
| band_oracle | 0.897 | +0.025 [-0.005, +0.056] | 58% | 0.50 | 0.90 |
| band_attn | 0.908 | +0.035 [+0.002, +0.071] | 82% | 0.50 | 0.91 |
| band_random | 0.890 | +0.018 [-0.011, +0.046] | 41% | 0.50 | 0.23 |
| box_oracle | 0.891 | +0.019 [-0.016, +0.049] | 43% | 0.51 | 0.91 |
| box_attn | 0.895 | +0.023 [-0.006, +0.051] | 53% | 0.51 | 0.85 |
| box_random | 0.881 | +0.008 [-0.015, +0.033] | 20% | 0.50 | 0.32 |

Paired (95% CI):
- band_attn − band_random: +0.018 [-0.011, +0.050]
- box_attn − box_random: +0.014 [-0.013, +0.041]
- band_attn − band_oracle: +0.010 [+0.000, +0.029]
- band_attn − full: -0.008 [-0.037, +0.021]
- box_attn − full: -0.020 [-0.053, +0.009]

## split calib (n=125); row AUROC 0.950, cell AUROC 0.924 (0.5 = chance)

| Setting | ANLS | vs low (paired, 95% CI) | Share of the low -> full gap | Token ratio | Answer cells inside the crop |
|---|---|---|---|---|---|
| low | 0.904 | +0.000 [+0.000, +0.000] |  | 0.25 |  |
| full | 0.958 | +0.053 [+0.004, +0.104] |  | 1.00 |  |
| band_oracle | 0.948 | +0.043 [-0.003, +0.090] | 81% | 0.49 | 0.94 |
| band_attn | 0.929 | +0.024 [-0.014, +0.064] | 45% | 0.49 | 0.89 |
| band_random | 0.923 | +0.018 [-0.012, +0.053] | 34% | 0.49 | 0.24 |
| box_oracle | 0.937 | +0.033 [-0.015, +0.082] | 61% | 0.51 | 0.91 |
| box_attn | 0.946 | +0.042 [-0.002, +0.088] | 79% | 0.51 | 0.88 |
| box_random | 0.919 | +0.015 [-0.024, +0.054] | 28% | 0.51 | 0.31 |

Paired (95% CI):
- band_attn − band_random: +0.006 [-0.031, +0.045]
- box_attn − box_random: +0.027 [-0.016, +0.073]
- band_attn − band_oracle: -0.019 [-0.058, +0.019]
- band_attn − full: -0.029 [-0.073, +0.016]
- box_attn − full: -0.011 [-0.054, +0.029]

