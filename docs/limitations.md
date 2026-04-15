# Limitations

## Population labels are not personal taste

Memotion's annotations summarize meme-level sentiment and emotion properties. They are not a user-preference dataset.

The global humour model is only a cold-start prior.

## Synthetic personas are simulation

The offline personalization experiment uses artificial latent user weights.

It is useful for validating learning dynamics and active pair selection, but its accuracy numbers are not evidence of real-user satisfaction.

## Humour depends on context

A meme can be funny because of cultural context, current events, social group, shared experiences, prior exposure, or timing.

A static content vector cannot represent all of these.

## Linear personalization

The user reward is linear for interpretability and sample efficiency.

That means interactions such as "likes sarcasm only when it is not offensive" are not represented perfectly.

## CLIP is optional

The CPU path can operate from meme text and semantic annotations.

This is cheaper but less genuinely multimodal. A complete visual experiment should precompute CLIP image embeddings.

## Dataset content

Meme datasets can include offensive or sensitive material. A public demo should offer filtering controls before broad deployment.

## Privacy

Real preference logs can reveal personal taste. The demo writes locally and does not upload feedback, but a production system would require stronger privacy and retention controls.
