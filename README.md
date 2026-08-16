# HumorDNA - Personalized Meme Recommendation from Pairwise Feedback

**Personalized meme recommendation from pairwise human feedback**

HumorDNA asks:

> **Can a recommender learn one person's sense of humour from only a small number of pairwise choices?**

The project uses a real meme pool from **Memotion** and separates:

1. a **global humour prior** learned from public meme annotations,
2. a **personal preference model** updated from pairwise feedback,
3. **active feedback selection** that asks the user about uncertain meme pairs.

The goal is not to classify memes as universally funny. It is to adapt ranking behavior to an individual.

## Core idea

Instead of asking a user for 1–5 star ratings:

```text
Which meme do you prefer?

Meme A        Meme B
   \            /
    \          /
     pairwise choice
           |
           v
 personalized reward model
```

For a user's reward vector `w`:

```text
reward(meme) = w^T x
```

and:

```text
P(A preferred to B)
= sigmoid(w^T (x_A - x_B))
```

The personalized model is regularized toward a population prior when feedback is scarce:

```text
pairwise logistic loss
+
lambda * ||w - w_global||^2
```

As feedback accumulates, the ranking can move away from the global prior.

## Dataset

The recommended real-data source is **SemEval-2020 Task 8: Memotion Analysis**.

The dataset provides meme images, corrected meme text, sentiment, and semantic annotations for humour, sarcasm, offensiveness, motivation and their intensity.

Those labels describe meme-level properties. They are **not treated as personal user preferences**.

Normalize the downloaded dataset with:

```bash
python scripts/prepare_memotion.py \
    --annotations path/to/labels.csv \
    --images path/to/images \
    --output data/memotion_manifest.csv
```

## Meme representation

The CPU-friendly path uses:

```text
corrected meme text
       |
       v
TF-IDF -> Truncated SVD
       |
       +-------------------+
                           |
semantic annotation -------+--> normalized meme vector
features                   |
                           |
optional CLIP embedding ---+
```

The semantic features include:

- sentiment
- humour intensity
- sarcasm intensity
- offensive intensity
- motivational intensity

For a stronger visual run:

```bash
python -m pip install -e ".[vision]"

python scripts/extract_clip_embeddings.py \
    --manifest data/memotion_manifest.csv \
    --output data/clip_embeddings.npz
```

Then:

```bash
python scripts/build_features.py \
    --manifest data/memotion_manifest.csv \
    --clip data/clip_embeddings.npz \
    --output data/meme_features_multimodal.joblib
```

The base repository remains usable without CLIP or a GPU.

## Global humour prior

Memotion's population humour-intensity signal is used as the target for a ridge model:

```text
text + non-target semantic features
              ↓
     population humour score
```

The `humour_intensity` feature itself is masked during this fit so the prior cannot trivially copy its target. The resulting weights provide a cold-start direction before personal feedback is observed.

```bash
python scripts/train_global_prior.py \
    --features data/meme_features.joblib \
    --output checkpoints/global_prior.joblib
```

## Active preference learning

Randomly asking questions can waste interactions.

HumorDNA also supports **uncertainty sampling**:

```text
sample candidate meme pairs
          |
          v
current preference model
          |
          v
choose the pair with prediction
closest to 50 / 50
```

The experiment compares:

```text
random pair selection
vs
uncertainty-driven pair selection
```

The question is:

> **How many feedback interactions are needed before the model becomes meaningfully personal?**

## Offline evaluation

There is no bundled large-scale dataset of persistent users giving repeated meme pair preferences.

The repository therefore does **not** fake a user study.

Instead, it defines deterministic synthetic preference personas over **real meme feature vectors**:

```text
sarcasm_fan
wholesome
edgy
positive_humor
low_offense
```

The hidden user vector creates pairwise choices, while the personalization algorithm must recover that ranking from sparse feedback.

Run:

```bash
python scripts/simulate_personas.py \
    --features data/meme_features.joblib \
    --prior checkpoints/global_prior.joblib \
    --output experiments/persona_learning.csv
```

Then compare active and random feedback:

```bash
python scripts/evaluate_personalization.py \
    --features data/meme_features.joblib \
    --prior checkpoints/global_prior.joblib \
    --output experiments/active_vs_random.csv
```

The learning curve is measured at:

```text
0, 5, 10, 20, 40, 80 interactions
```

using:

- pairwise preference accuracy
- Spearman ranking correlation
- improvement over the global prior
- random vs uncertainty-sampling learning curves

Simulation results are explicitly labelled as simulation results.

## Real interactive mode

The Streamlit app collects actual pairwise choices locally:

```bash
python -m pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

After every choice:

1. feedback is appended to a local CSV;
2. the personal model is reconstructed from the full feedback history;
3. the next uncertain pair is selected;
4. the recommendation ranking changes.

No feedback is uploaded by the application.

## Repository layout

```text
.
├── configs/
│   └── default.json
├── docs/
│   ├── methodology.md
│   └── limitations.md
├── experiments/
│   └── README.md
├── scripts/
│   ├── prepare_memotion.py
│   ├── extract_clip_embeddings.py
│   ├── build_features.py
│   ├── train_global_prior.py
│   ├── simulate_personas.py
│   ├── evaluate_personalization.py
│   └── make_smoke_memes.py
├── src/humordna/
│   ├── data.py
│   ├── features.py
│   ├── prior.py
│   ├── preference.py
│   ├── active.py
│   ├── evaluation.py
│   └── storage.py
├── app/
│   └── streamlit_app.py
└── tests/
```

## Installation

```bash
python -m pip install -e ".[dev]"
pytest -q
```

## Quick smoke run

The synthetic smoke data exists only to verify the software pipeline:

```bash
python scripts/make_smoke_memes.py \
    --output data/smoke \
    --items 80

python scripts/build_features.py \
    --manifest data/smoke/manifest.csv \
    --output data/smoke/features.joblib

python scripts/train_global_prior.py \
    --features data/smoke/features.joblib \
    --output data/smoke/prior.joblib

python scripts/evaluate_personalization.py \
    --features data/smoke/features.joblib \
    --prior data/smoke/prior.joblib \
    --output data/smoke/learning.csv
```

Smoke scores are never presented as real recommendation results.

## What this project is testing

The most useful result is not:

```text
"Model accuracy = X%"
```

It is a learning curve:

```text
personal preference accuracy
│
│                    uncertainty sampling
│                ╭──────────────────
│            ╭───╯
│        ╭───╯         random
│     ╭──╯       ╭────────────
│─────╯───────────╯
│
└──────────────────────────────
  0   5   10   20   40   80
       feedback interactions
```

That gives the project a clear cold-start and adaptation story.

## Limitations

- Memotion provides population annotations, not persistent per-user preference histories.
- Synthetic personas validate adaptation mechanics, not real humour understanding.
- Humour is culturally and temporally dependent.
- The personal reward function is intentionally linear for interpretability and sample efficiency.
- The CPU-only feature path is less visual than the optional CLIP-enhanced path.
- Meme datasets may contain offensive content.
- A real user study would need consent, privacy controls and a defined evaluation protocol.

See [`docs/limitations.md`](docs/limitations.md).

## Reference

Sharma et al.  
**SemEval-2020 Task 8: Memotion Analysis — The Visuo-Lingual Metaphor!**
