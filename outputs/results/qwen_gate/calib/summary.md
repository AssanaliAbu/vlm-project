Qwen2.5-VL-7B, DocVQA located questions; attention: gen, layer 23 of 28; crop covers 25% of the image; git 2970fd0ebc31b30a58f08ba7785ddc0c98e55e9f

## split test (n=125); row AUROC 0.948, cell AUROC 0.910 (0.5 = chance)

| Setting | ANLS | vs low (paired, 95% CI) | Share of the low -> full gap | Token ratio | Answer cells inside the crop |
|---|---|---|---|---|---|
| low | 0.844 | +0.000 [+0.000, +0.000] |  | 0.26 |  |
| full | 0.849 | +0.005 [-0.048, +0.057] |  | 1.00 |  |
| band_oracle | 0.854 | +0.010 [-0.041, +0.059] | 199% | 0.50 | 0.90 |
| band_attn | 0.865 | +0.021 [-0.034, +0.076] | 411% | 0.50 | 0.91 |
| band_random | 0.836 | -0.008 [-0.051, +0.038] | -147% | 0.50 | 0.23 |
| box_oracle | 0.839 | -0.004 [-0.054, +0.046] | -84% | 0.51 | 0.91 |
| box_attn | 0.856 | +0.012 [-0.033, +0.058] | 235% | 0.51 | 0.85 |
| box_random | 0.855 | +0.011 [-0.031, +0.056] | 220% | 0.50 | 0.32 |

Paired (95% CI):
- band_attn − band_random: +0.029 [-0.015, +0.071]
- box_attn − box_random: +0.001 [-0.031, +0.035]
- band_attn − band_oracle: +0.011 [-0.015, +0.040]
- band_attn − full: +0.016 [-0.023, +0.060]
- box_attn − full: +0.007 [-0.038, +0.053]

## split calib (n=125); row AUROC 0.950, cell AUROC 0.924 (0.5 = chance)

| Setting | ANLS | vs low (paired, 95% CI) | Share of the low -> full gap | Token ratio | Answer cells inside the crop |
|---|---|---|---|---|---|
| low | 0.819 | +0.000 [+0.000, +0.000] |  | 0.25 |  |
| full | 0.878 | +0.059 [-0.003, +0.123] |  | 1.00 |  |
| band_oracle | 0.857 | +0.039 [-0.022, +0.099] | 66% | 0.49 | 0.94 |
| band_attn | 0.841 | +0.022 [-0.038, +0.081] | 38% | 0.49 | 0.89 |
| band_random | 0.809 | -0.010 [-0.061, +0.042] | -16% | 0.49 | 0.24 |
| box_oracle | 0.852 | +0.034 [-0.025, +0.088] | 57% | 0.51 | 0.91 |
| box_attn | 0.835 | +0.016 [-0.039, +0.073] | 27% | 0.51 | 0.88 |
| box_random | 0.815 | -0.004 [-0.056, +0.046] | -7% | 0.51 | 0.31 |

Paired (95% CI):
- band_attn − band_random: +0.032 [-0.024, +0.088]
- box_attn − box_random: +0.020 [-0.029, +0.072]
- band_attn − band_oracle: -0.016 [-0.051, +0.017]
- band_attn − full: -0.036 [-0.096, +0.025]
- box_attn − full: -0.043 [-0.100, +0.017]

