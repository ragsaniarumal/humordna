from pathlib import Path
import numpy as np
import streamlit as st

from humordna.active import select_uncertain_pair
from humordna.features import load_feature_bundle
from humordna.preference import PersonalizedPreferenceModel
from humordna.prior import GlobalHumorPrior
from humordna.storage import append_feedback, read_feedback

st.set_page_config(page_title="HumorDNA", layout="wide")
st.title("HumorDNA")
st.caption("Teach a recommender your sense of humour through pairwise choices.")

feature_path = Path(
    st.sidebar.text_input(
        "Feature bundle",
        "data/meme_features.joblib",
    )
)
prior_path = Path(
    st.sidebar.text_input(
        "Global prior",
        "checkpoints/global_prior.joblib",
    )
)
feedback_path = Path(
    st.sidebar.text_input(
        "Feedback log",
        "feedback/my_preferences.csv",
    )
)

if not feature_path.exists() or not prior_path.exists():
    st.info("Build the feature bundle and global prior first.")
    st.stop()

bundle = load_feature_bundle(feature_path)
manifest = bundle["manifest"]
X = bundle["X"]
prior = GlobalHumorPrior.load(prior_path)

model = PersonalizedPreferenceModel(prior.weights)
id_to_idx = {
    str(mid): i
    for i, mid in enumerate(
        manifest["meme_id"].astype(str)
    )
}

feedback_rows = read_feedback(feedback_path)
seen_pairs = set()

for row in feedback_rows:
    if (
        row["meme_a"] in id_to_idx
        and row["meme_b"] in id_to_idx
    ):
        ia = id_to_idx[row["meme_a"]]
        ib = id_to_idx[row["meme_b"]]
        seen_pairs.add(tuple(sorted((ia, ib))))
        model.update(
            X[ia],
            X[ib],
            preferred=row["preferred"],
        )

st.sidebar.metric(
    "Feedback interactions",
    model.feedback_count,
)

if "pair" not in st.session_state:
    rng = np.random.default_rng(
        42 + model.feedback_count
    )
    st.session_state.pair = (
        select_uncertain_pair(
            model,
            X,
            rng,
            n_candidate_pairs=150,
            excluded=seen_pairs,
        )
    )

a, b = st.session_state.pair
left, right = st.columns(2)

def render(col, idx, label):
    row = manifest.iloc[idx]
    with col:
        image_path = Path(
            str(row.get("image_path", ""))
        )
        if image_path.exists():
            st.image(
                str(image_path),
                use_container_width=True,
            )
        st.write(str(row["text"]))
        return st.button(
            f"Prefer {label}",
            use_container_width=True,
        )

choose_a = render(left, a, "A")
choose_b = render(right, b, "B")

if choose_a or choose_b:
    preferred = "a" if choose_a else "b"
    append_feedback(
        feedback_path,
        str(manifest.iloc[a]["meme_id"]),
        str(manifest.iloc[b]["meme_id"]),
        preferred,
    )
    model.update(
        X[a],
        X[b],
        preferred=preferred,
    )
    seen_pairs.add(tuple(sorted((a, b))))
    rng = np.random.default_rng(
        42 + model.feedback_count
    )
    st.session_state.pair = (
        select_uncertain_pair(
            model,
            X,
            rng,
            n_candidate_pairs=150,
            excluded=seen_pairs,
        )
    )
    st.rerun()

st.divider()
st.subheader("Current recommendations")

ranking = model.rank(X)
shown = 0
cols = st.columns(4)

for idx in ranking:
    if int(idx) in (a, b):
        continue

    row = manifest.iloc[int(idx)]
    with cols[shown % 4]:
        image_path = Path(
            str(row.get("image_path", ""))
        )
        if image_path.exists():
            st.image(
                str(image_path),
                use_container_width=True,
            )
        st.caption(
            str(row["text"])[:140]
        )

    shown += 1
    if shown >= 8:
        break
