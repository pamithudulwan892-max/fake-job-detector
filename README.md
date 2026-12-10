# Fake Job Ad Checker

Paste a job ad and the app tells you how much it looks like a scam, which warning signs it found and which words pushed the score up.

**Live app:** https://pamithu-fake-job-checker.streamlit.app

![App screenshot](assets/app_screenshot.png)

## The main thing I found

My first model had 99% accuracy and caught 84% of the fake ads. That looked too good, so I checked how I was testing it.

Scammers post the same ad many times with small changes. With a normal random split, almost the same ad ends up in both the training and the test data, so the model only has to remember it. I grouped ads from the same company and near copies together, and kept each group fully on one side of the split. Then I tested again:

| How I tested the same model | Accuracy | Fake ads caught | Precision | PR-AUC |
|---|---|---|---|---|
| Random split, raw data | 98.7% | 84% | 88% | 0.92 |
| Random split, exact copies removed | 98.6% | 81% | 86% | 0.89 |
| **Split by company (honest test)** | **96.4%** | **42%** | **63%** | **0.52** |

![Split test](assets/split_test.png)

Accuracy hardly moved, because 95.5% of the ads are real and a model that always says "real" already gets 95.5%. The number that matters, fake ads caught, was cut in half. Removing exact copies alone did not fix it.

All numbers are 5-fold cross-validation averages. The honest PR-AUC also changes a lot between folds (0.22 to 0.66), because some scam campaigns look nothing like the others.

## How it works

1. **Cleaning** (`prep.py`): links, emails and phones in the data are replaced with unique codes that can give away the company, so I turn them into plain tokens. Exact copies are removed (17,880 ads become 15,690, with 707 fake).
2. **Grouping** (`prep.py`): ads are joined into one group if they share the company text or the description, or if their descriptions are very similar (TF-IDF cosine of 0.7 or more). This gives 4,085 groups.
3. **Model** (`train.py`): TF-IDF on single words and word pairs, then logistic regression with balanced class weights. I compared four models on the honest split:

| Model | PR-AUC | Fake ads caught | Precision |
|---|---|---|---|
| **Logistic regression** | **0.52** | 42% | 63% |
| Logistic regression (more regularised) | 0.48 | 48% | 45% |
| Naive Bayes | 0.34 | 58% | 20% |
| Random forest on SVD | 0.32 | 9% | 70% |

4. **Warning signs** (`checks.py`): simple rules for tricks like registration fees, WhatsApp contact and "no experience needed". They are separate from the model because the data is from 2012 to 2014 and misses newer scams.

For the "High risk" label in the app I chose a stricter threshold. In the honest test, 73% of the ads it flagged were really fake, and it caught 35% of all fake ads.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

To train again (downloads the data, takes about 15 minutes):

```bash
pip install matplotlib
python train.py
python tests/test_app.py
```

## Data

[EMSCAD](http://emscad.samos.aegean.gr/) (Employment Scam Aegean Dataset) by the University of the Aegean: 17,880 job ads from 2012 to 2014, of which 866 are fake. I used [this copy on Hugging Face](https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction) (listed as CC0). The file is 50 MB, so it is not in this repo.

## Limitations

- It misses more than half of fake ads from companies it has never seen. A low score does not mean an ad is safe.
- The ads are old, in English, and mostly from the US and UK. I have not tested it on Sri Lankan ads.
- The score is not a probability. It only says how close the writing is to the fake ads in the data.
- The model and thresholds were chosen with the same cross-validation folds, so the numbers can be slightly optimistic.

## Author

Pamithu Dulwan - [GitHub](https://github.com/pamithudulwan892-max) | [LinkedIn](https://www.linkedin.com/in/pamithu-dulwan/)
