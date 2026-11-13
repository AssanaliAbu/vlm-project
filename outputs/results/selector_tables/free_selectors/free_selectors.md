Training-free selectors from stored first-look features, scored by lookup (ANLS).

| Selector | DocVQA | InfographicVQA |
|---|---|---|
| table attention band | 0.813 | 0.488 |
| page | 0.649 | 0.353 |
| best band | 0.906 | 0.665 |
| last29 | 0.812 | 0.488 |
| last-upper | 0.814 | 0.485 |
| last29-smooth | 0.813 | 0.490 |
| last29/prior | 0.812 | 0.487 |
| qtok-mean | 0.787 | 0.446 |
| qtok-max | 0.771 | 0.433 |
| qtok-mean-L23 | 0.784 | 0.432 |
| last29+qtok | 0.809 | 0.481 |
| top1-heads | 0.809 | 0.487 |
| top3-heads | 0.809 | 0.489 |
| top5-heads | 0.812 | 0.485 |
| top10-heads | 0.814 | 0.485 |
| last23 | 0.806 | 0.477 |
| last35 | 0.812 | 0.484 |
| last41 | 0.807 | 0.475 |

Best heads on the training table (layer, head): L29H2, L23H2, L29H4, L29H0, L29H6, L23H5, L35H6, L23H1, L29H1, L35H2
Head scores on the training table by layer (rows: layers 23/29/35/41; columns: heads 0-7): [[0.602, 0.6354, 0.6395, 0.6263, 0.6071, 0.6359, 0.6025, 0.6208], [0.6386, 0.6351, 0.6412, 0.6162, 0.6388, 0.6343, 0.636, 0.6302], [0.6343, 0.6284, 0.6349, 0.6332, 0.6188, 0.6252, 0.6358, 0.6287], [0.6276, 0.6312, 0.6292, 0.6323, 0.6303, 0.6318, 0.6057, 0.6346]]
Mean layer-29 row profile by relative page position (10 bins, 1.0 = uniform): [1.084, 1.1, 1.159, 1.149, 1.079, 1.043, 0.93, 0.873, 0.755, 0.671]
