# Gated zoom: gate choice on the calibration split

Calibration questions: {'InfographicVQA': 300, 'DocVQA': 300}. Failure = first-look ANLS < 0.5. AUROC of low confidence for failure:

| Signal | pooled | InfographicVQA/280 | DocVQA/280 | InfographicVQA/560 | DocVQA/560 |
|---|---|---|---|---|---|
| maxp | 0.818 | 0.796 | 0.802 | 0.798 | 0.774 |
| margin | 0.807 | 0.780 | 0.793 | 0.792 | 0.770 |
| neg_entropy | 0.830 | 0.810 | 0.813 | 0.806 | 0.778 |

**Chosen signal: neg_entropy** (zoom iff signal < T).

Prior times (twoscale2 timing, 120 pages, both sets pooled): Stock-1120 223.5 ms.

- B = 280: t_firstlook 124.4 ms; t_zoom_extra 111.5 ms (band pre 11.7, band vision 29.6, LLM 70.3)
  - T_a = -0.625425: target 75% → zoom rate 0.388 (used 0.388); calib zoom rate InfographicVQA 0.537, DocVQA 0.240; calib policy ANLS InfographicVQA 0.585, DocVQA 0.858
  - T_b = -0.145276: target 85% → zoom rate 0.588 (used 0.588); calib zoom rate InfographicVQA 0.720, DocVQA 0.457; calib policy ANLS InfographicVQA 0.594, DocVQA 0.854
- B = 560: t_firstlook 151.1 ms; t_zoom_extra 113.0 ms (band pre 13.8, band vision 28.6, LLM 70.6)
  - T_a = -1.04163: target 75% → zoom rate 0.146 (used 0.146); calib zoom rate InfographicVQA 0.237, DocVQA 0.057; calib policy ANLS InfographicVQA 0.610, DocVQA 0.863
  - T_b = -0.429913: target 85% → zoom rate 0.344 (used 0.344); calib zoom rate InfographicVQA 0.457, DocVQA 0.230; calib policy ANLS InfographicVQA 0.614, DocVQA 0.869

Calibration ANLS per row:

- InfographicVQA: stock280 0.493; ts_p280_f25_a280 0.604; stock560 0.580; ts_p560_f25_a560 0.627; stock1120 0.642
- DocVQA: stock280 0.802; ts_p280_f25_a280 0.866; stock560 0.865; ts_p560_f25_a560 0.857; stock1120 0.859
