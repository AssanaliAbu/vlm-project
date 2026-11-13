Qwen2.5-VL-7B gate (lmms-eval, first questions of each task). Score = the task's main lmms-eval metric; ratio = visual tokens / full-resolution tokens.

| Run | docvqa_val score | docvqa_val ratio | chartqa score | chartqa ratio | vstar_bench score | vstar_bench ratio | Mean score | Mean ratio |
|---|---|---|---|---|---|---|---|---|
| attn_band | 0.9320 | 0.49 | 0.6980 | 0.46 | 0.6178 | 0.48 | 0.7493 | 0.48 |
| attn_box | 0.9292 | 0.51 | 0.7060 | 0.51 | 0.6545 | 0.51 | 0.7632 | 0.51 |
| full | 0.9396 | 1.00 | 0.7540 | 1.00 | 0.6963 | 1.00 | 0.7967 | 1.00 |
| low | 0.8930 | 0.26 | 0.6200 | 0.24 | 0.6178 | 0.25 | 0.7103 | 0.25 |
| random_band | 0.9050 | 0.49 | 0.6440 | 0.46 | 0.6911 | 0.48 | 0.7467 | 0.48 |
| random_box | 0.9044 | 0.50 | 0.6460 | 0.51 | 0.6702 | 0.50 | 0.7402 | 0.50 |

Share of the low -> full gap recovered (per task; mean of the tasks' scores):
- attn_band: docvqa_val +84%, chartqa +58%, vstar_bench +0%; overall +45%
- attn_box: docvqa_val +78%, chartqa +64%, vstar_bench +47%; overall +61%
- random_band: docvqa_val +26%, chartqa +18%, vstar_bench +93%; overall +42%
- random_box: docvqa_val +24%, chartqa +19%, vstar_bench +67%; overall +35%
