# Methodology

## Goal

HumorDNA studies **personalization speed**, not universal humour classification.

The core object is a user-specific reward model over meme representations.

## Meme representation

The base feature vector concatenates:

- a low-dimensional TF-IDF/SVD representation of corrected meme text;
- standardized Memotion semantic labels and intensities;
- an optional standardized CLIP image embedding.

The final vector is L2-normalized.

This keeps the base experiment CPU-friendly while allowing a stronger multimodal extension.

## Population prior

Memotion's humour-intensity annotation is the ridge-regression target. The corresponding humour-intensity input feature is masked during the fit to prevent direct target leakage; text and the remaining non-target item descriptors form the population model.

The ridge coefficients define `w_global`, interpreted only as a population-level cold-start direction.

## Pairwise personalization

For user weights `w`:

```text
r(x) = w^T x
```

For a pair `(a,b)`:

```text
P(a preferred to b)
= sigmoid(w^T (x_a - x_b))
```

The online objective is:

```text
L =
binary_logistic_loss
+
lambda * ||w - w_global||^2
```

The prior regularizer matters most when only a few interactions have been observed.

## Feedback selection

### Random

Choose two random candidate memes.

### Uncertainty sampling

For candidate pairs, calculate:

```text
|P(a > b) - 0.5|
```

and choose the smallest value.

This asks the user about a pair that the current model finds difficult to order.

## Synthetic personas

A public dataset containing thousands of persistent users with meme-pair preferences is not assumed.

For controlled algorithm evaluation, the repository creates deterministic hidden user reward vectors around the global prior:

```text
w_persona = w_global + personalized_direction
```

The items are real meme feature vectors; the preference labels are simulated.

This test answers:

> Can the adaptation algorithm recover a different ranking from sparse comparisons?

It does **not** answer:

> Does the model understand a real human's humour?

## Learning curves

At fixed feedback counts:

```text
0, 5, 10, 20, 40, 80
```

the model is evaluated on held-out pairs.

Metrics:

- pairwise preference accuracy
- Spearman correlation between predicted and hidden item rewards

The active-learning comparison uses the same representation and persona; only pair selection changes.

## Real-user mode

The Streamlit app collects actual local pairwise choices.

The application:

1. replays the user's saved feedback;
2. reconstructs the current preference vector;
3. asks an uncertain comparison;
4. updates recommendations.

No feedback is uploaded by the application.
