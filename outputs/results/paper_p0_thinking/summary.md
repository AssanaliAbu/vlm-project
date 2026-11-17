# P0 thinking-mode reference check: summary

Rule: notes/decisions.md 2026-11-17 16:00 UTC (stage 2: 16:15 UTC). Stock E4B, greedy `generate`, ANLS x 100.
Stage 1 verdict (InfographicVQA, 500 subset): **PARTLY**; stage 2 verdict (full set): **REPRODUCED**

## Stage 1: mode x budget x dataset

| Dataset | Budget | Report (thinking) | Non-thinking (ours) | Thinking (ours) | Thinking - non-thinking [95% CI] | n | Unfinished (t) | Hit cap (t) | Tokens/q n / t (think + answer) | s/q n / t |
|---|---|---|---|---|---|---|---|---|---|---|
| InfographicVQA | 280 | 54.8 | 47.3 | 58.5 | +11.2 [+7.3, +15.0] | 500 / 500 | 0 | 0 | 4.1 / 352 (348 + 4) | 0.084 / 1.83 |
| InfographicVQA | 1120 | 70.0 | 61.5 | 69.4 | +8.0 [+3.9, +11.7] | 500 / 500 | 0 | 0 | 4.4 / 301 (297 + 4) | 0.405 / 3.02 |
| DocVQA | 280 | - | 80.2 | - | - | 500 / - | - | - | 5.3 / - | 0.082 / - |
| DocVQA | 1120 | - | 87.4 | - | - | 500 / - | - | - | 5.5 / - | 0.402 / - |

Time per question = batch wall time / batch size (batched greedy generate, left padding).

Verdict detail (InfographicVQA): {"280": {"t": 58.5, "n": 47.33, "report": 54.8, "abs_dev": 3.7, "gap": 7.47, "closed": 11.17, "closed_frac": 1.5}, "1120": {"t": 69.43, "n": 61.47, "report": 70.0, "abs_dev": 0.57, "gap": 8.53, "closed": 7.96, "closed_frac": 0.93}}

## Reproduction of the stored non-thinking rows (`stock{B}_gen`, prefill_zoom_v2 test file)

| Set / budget | n | identical answers | ours | stored |
|---|---|---|---|---|
| InfographicVQA/280 | 500 | 477 | 47.33 | 47.29 |
| InfographicVQA/1120 | 500 | 478 | 61.47 | 61.66 |
| DocVQA/280 | 500 | 493 | 80.24 | 80.23 |
| DocVQA/1120 | 500 | 498 | 87.44 | 87.44 |

## Diagnostics of the thinking rows (parsing)

| Cell | think channel opened | empty answer though finished | answer > 8 words | ANLS if unfinished rows were scored on their parsed content |
|---|---|---|---|---|
| InfographicVQA/t280 | 449 / 500 | 0 | 10 | 58.5 |
| InfographicVQA/t1120 | 425 / 500 | 0 | 9 | 69.4 |

## Stage 2: thinking on the full InfographicVQA validation set

Non-thinking reference: P1 stock{B}_skip, full set (P1 rows found: {280: 2801, 1120: 2801}).

| Budget | Report | Thinking (full) | n | complete | Unfinished | P1 stock_skip (paired rows) | Thinking - P1 skip [95% CI] | s/q (t) |
|---|---|---|---|---|---|---|---|---|
| 280 | 54.8 | 58.3 | 2801 | True | 1 | 47.0 (2801) | +11.3 [+9.6, +13.0] | 2.05 |
| 1120 | 70.0 | 71.3 | 2801 | True | 1 | 62.0 (2801) | +9.3 [+7.9, +10.8] | 2.61 |

Stage 2 verdict detail: {"280": {"t": 58.29, "n": 47.03, "report": 54.8, "abs_dev": 3.49, "gap": 7.77, "closed": 11.26, "closed_frac": 1.45}, "1120": {"t": 71.29, "n": 61.98, "report": 70.0, "abs_dev": 1.29, "gap": 8.02, "closed": 9.32, "closed_frac": 1.16}}

Subset consistency, our n rows vs P1 skip rows (identical answers): {"280": {"n": 500, "pred_eq": 475}, "1120": {"n": 500, "pred_eq": 475}}

## Appendix: raw thinking outputs (first 5 subset questions per budget and dataset)

### InfographicVQA

**InfographicVQA j=0 qid=98313 budget=280**: 'Which social platform has heavy female audience?'; gold ['pinterest']; parsed answer 'Pinterest'; ANLS 1.00; finished True; 2 tokens

```text
Pinterest<turn|>
```

**InfographicVQA j=5 qid=98320 budget=280**: 'For which type of businesses is Instagram suitable?'; gold ['bakeries & coffee shops, travel agencies, art museums']; parsed answer 'Bakeries & Coffee Shops, Travel agencies, Art museums'; ANLS 1.00; finished True; 345 tokens

```text
<|channel>thought
1.  **Analyze the Request:** The user wants to know for which type of businesses Instagram is suitable, based on the provided "Social Media Platform Cheat Sheet." The answer must be a single word or phrase.

2.  **Locate Instagram in the Cheat Sheet:** I need to find the section dedicated to Instagram.

3.  **Examine the Instagram Section:**
    *   *Key differentiating trait:* (Description provided)
    *   *Best for:* Foot traffic, word-of-mouth awareness, engagement.
    *   *Resource and expertise level needed:* Medium to high.
    *   *Good for these business types:* (List provided)

4.  **Identify the Suitable Business Types:** The list under "Good for these business types" is:
    *   Bakeries & Coffee Shops
    *   Travel agencies
    *   Art museums

5.  **Formulate the Answer (Single Word or Phrase):** I need to summarize or list these types.

    *   *Option 1 (Listing):* Bakeries, travel agencies, and art museums. (A phrase)
    *   *Option 2 (Generalizing):* Businesses focused on visual appeal/experience. (A phrase)
    *   *Option 3 (Using the provided list):* Bakeries & Coffee Shops, Travel agencies, Art museums. (The most accurate direct answer)

6.  **Select the Best Answer:** Since the prompt asks for the types listed, providing the list is the most accurate response. I will use the listed categories.<channel|>Bakeries & Coffee Shops, Travel agencies, Art museums<turn|>
```

**InfographicVQA j=10 qid=98325 budget=280**: "What was the name of 'Snapchat' when it was launched?"; gold ['picaboo']; parsed answer 'Roundme'; ANLS 0.00; finished True; 218 tokens

```text
<|channel>thought
1.  **Analyze the Request:** The user has provided a long infographic/timeline about the history of social media and asked a specific question based on the text: "What was the name of 'Snapchat' when it was launched?" The answer must be a single word or phrase.

2.  **Scan the Infographic for "Snapchat":** I need to look at the timeline entries, specifically around the 2010s, for information about Snapchat's origin or name change.

3.  **Locate the Relevant Entry (2010/2013):**
    *   The timeline has a section around 2010/2013.
    *   The entry for 2013 mentions: "Snapchat was originally called **Roundme**."

4.  **Formulate the Answer:** The name was Roundme.

5.  **Final Check:** Does "Roundme" meet the criteria (single word or phrase)? Yes.<channel|>Roundme<turn|>
```

**InfographicVQA j=15 qid=98330 budget=280**: 'Which platform requires lots of high quality images and videos?'; gold ['instagram']; parsed answer 'Instagram'; ANLS 1.00; finished True; 2 tokens

```text
Instagram<turn|>
```

**InfographicVQA j=20 qid=98365 budget=280**: 'Which social networking platform has the second rank among their growth in the period 2008-2013?'; gold ['twitter']; parsed answer 'Twitter'; ANLS 1.00; finished True; 537 tokens

```text
<|channel>thought
1.  **Analyze the Request:** The user wants to know which social networking platform has the second rank among its growth in the period 2008-2013, based on the provided infographic. The answer must be a single word or phrase.

2.  **Examine the Infographic (Growth Section):** I need to look at the section titled "Growth in Social Media Users 2008-2013."

3.  **Identify the Platforms and Growth:**
    *   The infographic shows a timeline/chart with several platforms listed:
        *   Facebook (08 -> 09)
        *   Twitter (10 -> 11)
        *   LinkedIn (11 -> 12)
        *   Instagram (12 -> 13)

4.  **Determine the Ranking (Growth Rate/Magnitude):** The chart seems to be illustrating the *sequence* of growth or the *magnitude* of growth over time, but it doesn't explicitly provide a ranked list of total growth percentage for all platforms in a single comparison.

5.  **Re-evaluate the Visual Data:**
    *   The chart shows:
        *   Facebook (08-09)
        *   Twitter (10-11)
        *   LinkedIn (11-12)
        *   Instagram (12-13)
    *   The numbers (08, 09, 10, 11, 12, 13) likely represent years or stages.
    *   The visual representation (the size of the circles/bars, if they were present, or the order) is key.

6.  **Look for Explicit Ranking:** Since there is no explicit ranking (e.g., "1st, 2nd, 3rd"), I must interpret the visual flow. The platforms are listed chronologically in the growth timeline.

7.  **Hypothesize the Ranking based on the visual flow (if the flow implies rank):**
    *   1st (Start): Facebook
    *   2nd: Twitter
    *   3rd: LinkedIn
    *   4th: Instagram

8.  **Confirm the Interpretation:** Assuming the infographic presents the platforms in order of their relative growth or prominence during that period, Twitter is the second platform listed after Facebook.

9.  **Formulate the Answer:** The platform is Twitter. (Single word/phrase requirement met).<channel|>Twitter<turn|>
```

**InfographicVQA j=0 qid=98313 budget=1120**: 'Which social platform has heavy female audience?'; gold ['pinterest']; parsed answer 'Pinterest'; ANLS 1.00; finished True; 2 tokens

```text
Pinterest<turn|>
```

**InfographicVQA j=5 qid=98320 budget=1120**: 'For which type of businesses is Instagram suitable?'; gold ['bakeries & coffee shops, travel agencies, art museums']; parsed answer 'Bakeries & Coffee Shops, Travel agencies, Art museums'; ANLS 1.00; finished True; 366 tokens

```text
<|channel>thought
1.  **Analyze the Request:** The user wants to know for which type of businesses Instagram is suitable, based on the provided cheat sheet. The answer must be a single word or phrase.

2.  **Locate Instagram:** I need to find the section dedicated to Instagram in the image.

3.  **Examine the Instagram Section:**
    *   Key differentiating trait: (Description)
    *   Best for: Foot traffic, word-of-mouth awareness, engagement
    *   Resource and expertise level needed: Medium to high
    *   Good for these business types: Bakeries & Coffee Shops, Travel agencies, Art museums

4.  **Formulate the Answer:** The list of suitable businesses is "Bakeries & Coffee Shops, Travel agencies, Art museums." Since the request asks for a single word or phrase, I should list the examples provided.

5.  **Refine the Answer (Single Word/Phrase):** I can list the categories or provide a representative phrase. Listing the examples is the most accurate way to answer based on the source material.

    *   *Option 1 (List):* Bakeries & Coffee Shops, Travel agencies, Art museums
    *   *Option 2 (Generalization):* Visual/Creative businesses (This is inferred, but the list is specific).

6.  **Select the Best Option:** Since the source provides specific examples, I will use those examples as the phrase.

7.  **Final Check:** The question asks "For which type of businesses is Instagram suitable?" The answer must be a single word or phrase. "Bakeries & Coffee Shops, Travel agencies, Art museums" fits the criteria.<channel|>Bakeries & Coffee Shops, Travel agencies, Art museums<turn|>
```

**InfographicVQA j=10 qid=98325 budget=1120**: "What was the name of 'Snapchat' when it was launched?"; gold ['picaboo']; parsed answer 'Picaboo'; ANLS 1.00; finished True; 283 tokens

```text
<|channel>thought
1.  **Analyze the Request:** The user wants to know the name of 'Snapchat' when it was launched, based on the provided infographic. The answer must be a single word or phrase.

2.  **Scan the Infographic for "Snapchat":** I need to look at the timeline entries for 2011 or later.

3.  **Locate the Relevant Entry (2011):**
    *   The entry for 2011 mentions: "LAUNCH OF SNAPCHAT. Snapchat, an image messaging app, is launched in September after being tested as an iOS only app known as Picaboo in July. One of the founding members is pushed out before Snapchat is released."

4.  **Identify the Launch Name:** The text states it was tested as an iOS only app known as **Picaboo** in July, before being released as Snapchat.

5.  **Formulate the Answer:** The name used during the testing phase (which is the context of the launch information provided) was Picaboo.

6.  **Final Check:** The question asks for the name when it was launched. The text specifies it was tested as "Picaboo" before the official release as Snapchat. "Picaboo" is the most accurate answer based on the text. (Single word/phrase requirement met).<channel|>Picaboo<turn|>
```

**InfographicVQA j=15 qid=98330 budget=1120**: 'Which platform requires lots of high quality images and videos?'; gold ['instagram']; parsed answer 'Instagram'; ANLS 1.00; finished True; 2 tokens

```text
Instagram<turn|>
```

**InfographicVQA j=20 qid=98365 budget=1120**: 'Which social networking platform has the second rank among their growth in the period 2008-2013?'; gold ['twitter']; parsed answer 'Twitter'; ANLS 1.00; finished True; 807 tokens

```text
<|channel>thought
1.  **Analyze the Request:** The user wants to know which social networking platform had the second rank in growth between 2008 and 2013, based on the provided infographic. The answer must be a single word or phrase.

2.  **Examine the Infographic (Social Media Growth section):**
    *   The section is titled "Social Media Growth."
    *   It lists four platforms with growth data (2008-2013).
    *   **Facebook:** "From 2008-2013 Facebook jumped from 100 million users to over 1 billion users." (This is the largest growth/highest rank).
    *   **Twitter:** "From 2008-2013 Twitter jumped from 6 million users to over 232 million users."
    *   **LinkedIn:** "From 2008-2013 LinkedIn jumped from 33 million users to over 225 million users."
    *   **Instagram:** "From 2010-2013 Instagram jumped from 1 million users to over 150 million users."

3.  **Determine the Ranking (Growth/Scale):**
    *   Rank 1 (Highest Growth/Scale): Facebook (100M to 1B+)
    *   Rank 2: LinkedIn (33M to 225M+)
    *   Rank 3: Twitter (6M to 232M+)
    *   Rank 4: Instagram (1M to 150M+)

    *Self-Correction/Refinement:* The question asks for the "second rank among their growth." While Twitter's final number (232M) is higher than LinkedIn's (225M), the infographic presents the data in a specific order (Facebook, Twitter, LinkedIn, Instagram) and the growth figures are presented as jumps. Let's compare the *final* user count or the *magnitude* of the jump.

    *   Facebook: ~10x jump (100M -> 1B)
    *   Twitter: ~38x jump (6M -> 232M)
    *   LinkedIn: ~6.8x jump (33M -> 225M)
    *   Instagram: ~150x jump (1M -> 150M)

    If ranking by *magnitude of growth (multiplication factor)*:
    1. Instagram (150x)
    2. Twitter (38x)
    3. LinkedIn (6.8x)
    4. Facebook (10x)

    If ranking by *final user count*:
    1. Facebook (1B+)
    2. Twitter (232M+)
    3. LinkedIn (225M+)
    4. Instagram (150M+)

    *Re-reading the infographic structure:* The platforms are listed in a visual hierarchy, and the text describes the growth. Given the ambiguity, I must rely on the most straightforward interpretation of "rank among their growth." Often, in these types of charts, the ranking is based on the final scale or the visual presentation.

    Let's stick to the final user count, as it is the most objective measure of scale achieved during the period:
    1. Facebook (1 Billion+)
    2. Twitter (232 Million+)
    3. LinkedIn (225 Million+)
    4. Instagram (150 Million+)

    The second rank is Twitter.

4.  **Final Answer Formulation:** The platform is Twitter. (Single word/phrase).<channel|>Twitter<turn|>
```
### DocVQA
