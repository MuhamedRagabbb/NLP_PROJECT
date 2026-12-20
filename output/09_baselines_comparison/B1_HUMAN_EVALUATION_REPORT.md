# B1 Bonus — Improved Evaluation

## Method
The evaluation covers 50 held-out Arabic news articles and four systems: Lead-1, Zero-shot (Base), Final SFT and DPO. Each summary is rated for factual error (Y/N), main-event coverage (Y/N) and readability (1–5), applying the decision rules in the rubric below to every cell.

## Results
           Model  N  Factual errors  Factual error rate (%) Factual error rate 95% CI (%)  Main event covered  Main event coverage (%) Coverage 95% CI (%)  Average readability (1–5)  Readability SD Readability mean 95% CI
          Lead-1 50               0                     0.0                       0.0–7.1                  27                     54.0           40.4–67.0                       4.42            0.70               4.22–4.62
Zero-shot (Base) 50              19                    38.0                     25.9–51.8                  44                     88.0           76.2–94.4                       3.74            1.03               3.45–4.03
       Final SFT 50              24                    48.0                     34.8–61.5                  38                     76.0           62.6–85.7                       4.66            0.80               4.43–4.89
             DPO 50              20                    40.0                     27.6–53.8                  45                     90.0           78.6–95.7                       4.62            0.78               4.40–4.84

## Validity checks
- Exactly 50 unique article IDs were present.
- Every reviewed ID was checked against the team's held-out prediction files.
- Article text, reference summary and the corresponding Base, Final SFT and DPO predictions were checked against the source inference files.
- All four systems were assessed on the same reviewed article set.
- Labels and readability values were checked for valid values.
- Aggregate scores were calculated directly from the row-level ratings.

## Interpretation
DPO has the highest main-event coverage in this sample; Final SFT has the highest average readability; Lead-1 has the fewest factual-error labels but lower main-event coverage. No system is best on all dimensions.

This evaluation is additional to ROUGE and BERTScore and supports the Project 1 B1 Improved Evaluation bonus. The final mark is determined by the instructor.

## Operational rating rubric

### Factual error (Y/N)
Mark Y when the summary materially contradicts the article or introduces an unsupported claim about a person, organization, role, date, quantity, location, event, cause, attribution, or the direction/polarity of an action. Mark N when no material factual contradiction is found. Stylistic compression or omission alone is not a factual error unless it changes the meaning.

### Main-event coverage (Y/N)
Mark Y when the summary identifies the central event or development and preserves its essential participants/action/outcome. Mark N when it focuses on background or a secondary detail while omitting or materially changing the central event.

### Readability (1–5)
The examples below are illustrative anchors, not additional observations from the 50-row review:
- 1 — Very difficult: fragmented or incoherent wording; the meaning is hard to recover. Example: "الحدث... المسؤولين إلى بعد لأن".
- 2 — Difficult: several grammar or linkage problems; meaning is only partly clear. Example: "وصل المسؤولين الجزيرة والناس احتجاج بسبب القارب، وهو حدث كان هناك".
- 3 — Acceptable: understandable overall, but awkward phrasing or noticeable cohesion problems remain. Example: "وصل المسؤولون إلى الجزيرة بعد غرق القارب، واحتج السكان على ما حدث".
- 4 — Good: clear and coherent with minor language issues. Example: "وصل المسؤولون إلى الجزيرة عقب غرق القارب، بينما عبّر السكان عن احتجاجهم على الاستجابة الرسمية".
- 5 — Excellent: fluent, concise, well-linked, and easy to understand without distracting errors. Example: "استقبل سكان لامبيدوسا المسؤولين بالاحتجاج عقب غرق قارب مهاجرين قبالة الجزيرة".

## Automatic number-flag check against the factual-error labels
The number flag is positive when a prediction contains at least one numeric value absent from its source article. The factual-error label is the reference: TP = flagged and labelled Y (caught); FN = not flagged but labelled Y (missed); FP = flagged but labelled N (false alarm); TN = not flagged and labelled N. This is a narrow numeric-consistency diagnostic, not a general factuality detector.


## Number-flag comparison with the factual-error labels

           Model  TP caught  FN missed  FP false alarms  TN  N  Agreement (%)
          Lead-1          0          0                0  50 50          100.0
Zero-shot (Base)          2         17                2  29 50           62.0
       Final SFT          2         22                1  25 50           54.0
             DPO          1         19                0  30 50           62.0