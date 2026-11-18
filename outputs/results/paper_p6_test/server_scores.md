# P6: RRC server scores (hidden test sets), as read by the user from the website

Rule: `notes/decisions.md`, 2026-11-18 (P6, amended, and the upload-procedure entry). One upload per file; every score is recorded here whatever it is.
Server limit: 1 private submission per task (deleted automatically after 1 month), so files go up one at a time: upload → record → delete → next.
Source of each row: the user's screenshot of the Task results table (4 decimals).

## Task 1, Single Page Document VQA (DocVQA test, 5,188 questions), ANLS

| File | Submission id | Read on | Score | Figure/Diagram | Form | Table/List | Layout | Free_text | Image/Photo | further columns |
|---|---|---|---|---|---|---|---|---|---|---|
| `docvqa_g50_p560.json` | 139856 | 2026-11-18 | 0.8867 | 0.8176 | 0.9043 | 0.8959 | 0.8847 | 0.8744 | 0.7945 | cut off in the screenshot (table continues to the right) |
| `docvqa_stock1120_skip.json` | not noted | 2026-11-18 | 0.8915 | 0.8373 | 0.9201 | 0.8865 | 0.8996 | 0.8645 | 0.8002 | not given (user pasted the first seven columns) |
| `docvqa_stock560_skip.json` | not noted | 2026-11-18 | 0.8694 | 0.8005 | 0.8946 | 0.8706 | 0.8811 | 0.8410 | 0.8151 | not given |

Validation reference (F29, 5,349 questions): g50_p560 0.880, stock560 0.851, stock1120 0.873.

Stock line at the g50 point's measured test time (weight on Stock-1120 = 0.255, from `summary.md`): 0.8694 + 0.255 × (0.8915 − 0.8694) = 0.8750. g50_p560 − line = +0.0117 (validation, device a: +0.024). g50_p560 − Stock-1120 = −0.0048 (validation: +0.007).

## Task 3, Infographics VQA (InfographicVQA test, 3,288 questions), ANLS

(no upload yet)
