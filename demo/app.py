import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = "muhamedkhaleed/toxic-distilbert"
BASE = "distilbert/distilbert-base-uncased"

st.set_page_config(page_title="Toxic comment classifier", layout="centered")
st.title("Toxic comment classifier (DistilBERT)")
st.write(
    "Type a comment and get a toxicity score from a DistilBERT model fine-tuned on public Civil Comments data. "
    "Code: [Toxic-Comment-Classifier](https://github.com/MuhaamedKhaleed/Toxic-Comment-Classifier). "
    f"Weights: [{REPO}](https://huggingface.co/{REPO}). Encoder: distilbert-base-uncased (Apache-2.0)."
)
st.warning(
    "Honest limits: binary toxic / not toxic only, English only, trained on 60,000 Civil Comments, so the score is "
    "not a calibrated probability and it makes mistakes both ways (it can flag harmless text and miss subtle abuse). "
    "On a held-out balanced test of 10,000 comments F1 is 0.89; on real-world mix (about 8% toxic) precision is only "
    "0.37 at the 0.5 cutoff, so many flags are false alarms. Not for moderation decisions."
)


@st.cache_resource(show_spinner="Loading model...")
def load():
    try:
        tok = AutoTokenizer.from_pretrained(REPO)
    except Exception:
        tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(REPO).eval()
    return tok, model


def score(text: str) -> float:
    tok, model = load()
    enc = tok(text, return_tensors="pt", truncation=True, max_length=96)
    with torch.no_grad():
        logits = model(**enc).logits[0]
    return float(torch.softmax(logits, dim=-1)[1])


examples = ["Have a lovely day, thanks for the help!", "You are a pathetic idiot and nobody likes you.", "This movie was terrible, the plot made no sense."]
cols = st.columns(len(examples))
for i, ex in enumerate(examples):
    if cols[i].button(f"example-{i + 1}"):
        st.session_state["t"] = ex
text = st.text_area("Comment", key="t", height=120)
if text.strip():
    p = score(text)
    st.metric("Toxic score", f"{p:.2f}")
    st.progress(min(max(p, 0.0), 1.0))
    (st.error if p >= 0.5 else st.success)("Flagged as toxic (score >= 0.5)" if p >= 0.5 else "Not flagged (score < 0.5)")
