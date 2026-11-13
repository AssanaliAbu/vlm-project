Trained row selectors (frozen Gemma, heads under 0.5M parameters), scored by lookup in the validation tables; mean ± std over seeds [0, 1, 2]. Baselines: DocVQA: page 0.649, random band 0.706, top band 0.726, attention band 0.813, best band 0.906; InfographicVQA: page 0.353, random band 0.387, top band 0.368, attention band 0.488, best band 0.665

| Head / inputs / start | Params | DocVQA ANLS | vs attention band | gate AUROC | InfographicVQA ANLS | vs attention band | gate AUROC |
|---|---|---|---|---|---|---|---|
| cnn / att+qatt / residual | 223907 | 0.780 ± 0.006 | -0.033 | 0.653 | 0.446 ± 0.007 | -0.042 | 0.602 |
| tf / att+qatt / residual | 206819 | 0.779 ± 0.005 | -0.034 | 0.646 | 0.426 ± 0.001 | -0.061 | 0.599 |
| mlp / att+qatt / residual | 173507 | 0.800 ± 0.002 | -0.013 | 0.655 | 0.434 ± 0.002 | -0.054 | 0.600 |
| cnn / att / residual | 222179 | 0.780 ± 0.001 | -0.033 | 0.656 | 0.442 ± 0.002 | -0.046 | 0.605 |
| cnn / att29 / residual | 211811 | 0.788 ± 0.003 | -0.025 | 0.651 | 0.443 ± 0.005 | -0.045 | 0.596 |
| cnn / qatt / residual | 210083 | 0.784 ± 0.002 | -0.029 | 0.656 | 0.439 ± 0.002 | -0.049 | 0.604 |
| cnn / att+qatt / scratch | 223907 | 0.790 ± 0.004 | -0.022 | 0.655 | 0.448 ± 0.003 | -0.040 | 0.601 |
| tf / att+qatt / scratch | 206819 | 0.785 ± 0.005 | -0.028 | 0.649 | 0.452 ± 0.001 | -0.036 | 0.603 |
| cnn / att+qatt / scratch / SHUFFLED | 223907 | 0.702 ± 0.007 | -0.110 | 0.657 | 0.385 ± 0.006 | -0.103 | 0.606 |
| cnn / att+qatt / residual / SHUFFLED | 223907 | 0.701 ± 0.004 | -0.112 | 0.663 | 0.380 ± 0.005 | -0.107 | 0.606 |
| cnn / att+qatt / residual / 25% data | 223907 | 0.779 ± 0.003 | -0.034 | 0.647 | 0.440 ± 0.003 | -0.048 | 0.606 |
| cnn / att+qatt / residual / 50% data | 223907 | 0.783 ± 0.003 | -0.030 | 0.638 | 0.451 ± 0.003 | -0.037 | 0.591 |
