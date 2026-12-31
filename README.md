# AI Multi-Label Emotion Classifier (Day 36)

One comment, several emotions at once. GoEmotions, 28 labels, TF-IDF plus one-vs-rest logistic regression - and the finding that the decision threshold mattered more than the model.

## Data and split

- GoEmotions (Google Research): 43,410 train / 5,426 dev / 5,427 test Reddit comments, 28 labels (27 emotions plus neutral). Mean 1.17 true labels per test comment, so most comments carry one emotion and a long tail carries two or three.

- **Which split did the selecting:** the regularisation strength C and every per-label decision threshold were chosen on the dev split. The test split was scored once, after those choices were fixed.

## Model

TF-IDF (word 1-2 grams, min_df 3, sublinear) into one-vs-rest logistic regression over the 28 labels. C picked from {0.5, 2.0} on dev micro-F1; the model reported used C = 2.0.

## Results (test split, scored once)

| Variant | Micro F1 | Macro F1 | Precision@1 | Subset accuracy |
| --- | --- | --- | --- | --- |
| 0.5 threshold everywhere | 0.438 | 0.264 | 58.0% | 30.2% |
| per-label thresholds from dev | 0.556 | 0.424 | 58.0% | 37.4% |
| baseline: always predict the 3 most frequent labels | 0.234 | 0.028 | - | - |

Always predicting neutral gets 32.9% precision@1 on this test set, because a third of the comments carry it.

## What the numbers say

- **The ranking was right; the threshold was wrong.** Per-label thresholds tuned on dev took micro-F1 from 0.438 to 0.556 and macro-F1 from 0.264 to 0.424, while precision@1 did not move at all (58.0% both ways). The model already put the right emotion on top; a single 0.5 cut simply refused to say so for rare labels.

- **A fixed threshold is a bias against rare labels.** At 0.5 the model predicts 0.52 labels per comment when the truth is 1.17. After tuning it predicts 1.32 - slightly over, but with far better recall on the long tail, which is what macro-F1 rewards.

- **Macro-F1 is the honest number here.** Micro-F1 is dominated by neutral and admiration; macro-F1 gives every one of the 28 labels the same weight, and that is where a multi-label model actually shows its weaknesses (grief, remorse, pride, relief have very little data).

- **Bag-of-words has a ceiling.** No context, no sarcasm, no negation beyond bigrams. A fine-tuned transformer would beat this, and this project does not claim otherwise.

## Caveats

- One dataset (English Reddit comments), one model family, one seed. Thresholds tuned on dev are applied to test; in production they would need re-tuning as the label mix drifts.

- Annotations are crowdsourced single-annotator labels with a known agreement ceiling, so some of the remaining error is label noise, not model error.

## Run it

```
pip install -r requirements.txt
./fetch.sh              # downloads train/dev/test.tsv and emotions.txt
python multilabel.py    # writes results.json
```
