# ATIS Intent Classifier: a High-Confidence Escalation Router

## What this is

A single-notebook benchmark of four text classifiers, framed as the "first half" of a chatbot escalation system. The premise: a deployed chatbot can confidently handle the common intents it was trained for and should escalate everything else (rare intents, ambiguous phrasing, things outside its scope) to a human. To make that work, you need a classifier that **knows when it doesn't know** — one that's willing to predict an "I don't recognize this" bucket instead of forcing every query into a known class.

This project tests whether different classifier families differ on that specific behaviour, on a small, controlled dataset.

## The dataset (ATIS)

[ATIS](https://www.kaggle.com/datasets/hassanamin/atis-airlinetravelinformationsystem) is a classic intent-classification corpus of ~5,800 spoken-style queries about airline travel ("show me flights from boston to denver tomorrow morning"). Each query has one of ~25 intent labels (`atis_flight`, `atis_airfare`, `atis_ground_service`, etc.). It's severely imbalanced — `atis_flight` alone is ~70% of the data, and several intents have fewer than 10 examples in the entire dataset.

## The escalation framing

Rather than treat every rare intent as its own class, all intents with **fewer than 10 examples are merged into a single synthetic `other` class**. That `other` class becomes the proxy for "queries the chatbot wasn't built for" — the things a real escalation router would need to flag.

So the central question becomes: **how well can each model recall the `other` class?** A model that never predicts `other` is useless as an escalation signal, no matter how good its overall accuracy looks.

## What I built

A single Jupyter notebook (`Escalation Detection Model.ipynb`) that, end-to-end:

1. Pulls the ATIS dataset from Kaggle, merges rare intents into `other`, and stratified-splits 70/15/15.
2. Trains and evaluates **four classifiers** on the same data:
   - **TF-IDF + Logistic Regression** (naive)
   - **TF-IDF + Logistic Regression** (class-weighted)
   - **DistilBERT** fine-tuned (naive), with a learning-rate sweep over `{1e-5, 3e-5, 5e-5}`
   - **DistilBERT** fine-tuned (class-weighted, custom `WeightedTrainer` with balanced cross-entropy)
3. Scores all four on the held-out test set, writes per-class reports, confusion matrix heatmaps, error CSVs, and a final results JSON.

**Primary metric:** recall on the `other` class. **Secondary:** macro-F1 (so the imbalance doesn't let majority-class accuracy paper over real failures).

The full pipeline runs on a free Colab T4 in about 30 minutes.

## Headline results (test set)

| Model | Accuracy | Macro-F1 | Recall on "other" |
|---|---:|---:|---:|
| TF-IDF + LogReg, naive          | 0.90 | 0.339 | 0.00 |
| TF-IDF + LogReg, class-weighted | 0.93 | 0.822 | 0.00 |
| DistilBERT, naive               | —    | 0.945 | 0.67 |
| DistilBERT, class-weighted      | —    | 0.934 | 0.67 |

The big finding: **only the transformer ever predicts `other`.** Both TF-IDF variants score zero recall on the escalation class regardless of weighting, while both DistilBERT variants get 2-of-3 right. Class weighting helps the linear model dramatically but slightly hurts DistilBERT — discussed below.

## How to read this repo

- `Escalation Detection Model.ipynb` — the entire pipeline, fully annotated section by section. Open this first.
- `data/{train,val,test}.csv` — the exact 70/15/15 split used (with the `other` remap already applied), so results are reproducible without re-pulling Kaggle.
- `errors/errors_distilbert_{naive,weighted}.csv` — every test-set misclassification, with true and predicted labels. The error analysis below walks through them.
- The rest of this README is the project report: discussion of *why* the results came out this way, what the limitations are, and what would come next.

---

## Discussion

**Class weighting helped Logistic Regression a lot (macro-F1: 0.339 → 0.822) but didn't help DistilBERT (0.945 → 0.934).**

The linear model only learns from the ~3,500 training examples it sees. Over 70% of those are `atis_flight`, and several intents have fewer than 10 examples. Without weighting, the model has no reason to predict rare classes (8 of 16 classes got 0% recall). Class weighting fixes this by making rare class mistakes more expensive.

DistilBERT is different. It comes pretrained on a huge amount of text, so it already understands the difference between meals, ground transport, abbreviations, and so on before it ever sees ATIS. It doesn't need extra help to attempt rare classes. Adding weights on top didn't help — and actually introduced new mistakes, like predicting `atis_flight` for *"what is booking class c"* (clearly an abbreviation question).

**The "other" recall result partly supports the project's main idea.** Both DistilBERT variants got 67% recall on "other." Both TF-IDF variants got 0%. No count-based model ever predicted "other"; both transformer models did. That's a real capability gap. The catch: with only 3 "other" examples in test, the metric only takes four possible values (0%, 33%, 67%, 100%). The direction is clear; the size of the gap is not strongly measurable on this dataset.

**Error analysis (7 errors / 747 for naive, 9 / 747 for weighted) shows three patterns:**

1. *Genuinely ambiguous queries.* *"What is the transportation time from the airport to boston"* contains both "transportation" and "time" — a human could reasonably tag this either way. These errors come from the labels, not the model.
2. *Compound intents collapsed to one part.* The compound class `atis_flight#atis_airfare` had only 15 training examples. When the model sees a flight-and-cost query, it picks the dominant part (`atis_flight`). This is unavoidable with that little data.
3. *Probably mislabeled examples.* *"What does flight code us mean"* is labeled `atis_flight` but is literally an abbreviation question. The naive model also flagged *"in flight meal oakland to philadelphia saturday"* as "other" — which arguably matches the project's intent better than the gold `atis_flight` label, since meal-related intents were merged into "other." This actually supports the escalation framing: the model is catching cases the labels themselves treat as edge cases.

The weighted variant added new mistakes the naive model didn't make — like predicting `atis_airline` for a clear flight query about Washington and San Francisco. On this dataset, weighting DistilBERT didn't pay off.

---

## Limitations

**The "other" class has only 3 examples in test.** This is the biggest caveat. The primary metric only takes four values on test (0%, 33%, 67%, 100%). The jump from 0% (baselines) to 67% (DistilBERT) is real, but small differences between the two DistilBERT variants are within the metric's resolution.

**ATIS is a small, clean, single-domain dataset.** Real chatbot messages have typos, mixed languages, conversational context, and references to past interactions. None of that exists here. The dataset also has some likely-mislabeled examples, which limits how much weight to put on any single percentage point.

**This project benchmarks the classifier, not a full escalation system.** The framing assumes a confidence-threshold layer that decides when to escalate. That layer isn't built here. A real system would also need to calibrate the model's confidence scores, since transformer probabilities are usually overconfident by default.

**CUDA non-determinism** caused ~0.01–0.03 macro-F1 noise between runs in early experiments. This is part of how GPUs work and isn't fully fixable.

---

## Reproducibility

- Random seed: `42` everywhere (sklearn `random_state`, transformers `seed`)
- Splits saved as `train.csv` / `val.csv` / `test.csv` in the repo
- Trained model checkpoints, label mappings (`label_mappings.json`), and class weights (`class_weights.pt`) saved as artifacts
- Final test artifacts: `test_results.json`, `confusion_matrix.csv`, and error CSVs for both DistilBERT variants
- The full notebook runs end-to-end on a free Colab T4 in about 30 minutes

---

## What I'd do next

**Build and calibrate the confidence-threshold escalation layer.** This is the natural next step. The current model produces probabilities, but transformers are known to be overconfident, so those probabilities aren't reliable as-is. Before using max-softmax as an escalation signal, the model would need temperature scaling or similar calibration on the validation set. The end-to-end question would then be: of the queries that should escalate, how many does the system actually flag?

**Test this on Agent-Zero (my work project)'s' real WhatsApp data.** I have ~14,000 messages from real whatsapp conversations. Tagging a subset by intent and re-running this benchmark on noisy, multilingual production text would show whether DistilBERT's advantage holds in the real world — and whether the escalation framing actually works when the long tail is genuinely diverse rather than a small handful of compound classes.