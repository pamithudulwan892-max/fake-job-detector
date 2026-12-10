import html
import json
import re
from pathlib import Path

import joblib
import streamlit as st

from checks import warning_signs
from prep import clean

ROOT = Path(__file__).parent
MIN_WORDS = 40

st.set_page_config(page_title="Fake Job Ad Checker", layout="centered")

SCAM = """Data Entry Clerk - Work From Home

We are urgently hiring data entry clerks to work from home. No experience needed, we provide full training. Earn $500 per week working only 2 hours a day from your own computer. You must have a computer with internet access and basic typing skills.

Immediate start. To receive your first payment please send a copy of your bank details and a refundable deposit of $50 for your training kit. Limited slots available, contact our hiring manager on WhatsApp today or email dataentry.jobs@gmail.com"""

REAL = """Junior Data Analyst - Colombo

We are a software company building logistics tools for customers across Europe and Asia. Our data team of six people is looking for a junior analyst to work with our product managers and engineers.

You will write SQL queries, build dashboards, clean data from different systems and present what you find to the team every two weeks.

Requirements: a degree or final year in data science, statistics or computer science, good SQL and Python, and clear written English. Experience with Power BI is a plus.

We offer flexible hours, a learning budget, health insurance and a mentor for your first six months."""


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "model" / "model.joblib"), json.loads((ROOT / "model" / "metrics.json").read_text())


def suspicious_words(model, text, top=10):
    vec, clf = model[0], model[-1]
    row = vec.transform([text]).tocoo()
    names = vec.get_feature_names_out()
    parts = sorted(((v * clf.coef_[0][j], names[j]) for j, v in zip(row.col, row.data)), reverse=True)
    return [w for c, w in parts[:top] if c > 0]


def highlight(text, words):
    out = html.escape(text).replace("$", "&#36;")
    if words:
        # longest first so "data entry" wins over "data"
        pat = "|".join(r"\W+".join(map(re.escape, w.split())) for w in sorted(words, key=len, reverse=True))
        out = re.sub(rf"\b({pat})\b", r"<span style='background:#F6D5CC;color:#222;border-radius:3px'>\1</span>",
                     out, flags=re.I)
    return re.sub(r"\n+", "<br><br>", out)


model, metrics = load_model()
st.title("Fake Job Ad Checker")
st.write("Paste a job ad. A model trained on about 15,700 real and fake ads scores the writing, "
         "and a separate list checks for common scam tricks.")

tab_check, tab_model, tab_about = st.tabs(["Check an ad", "How good is it?", "About"])

with tab_check:
    c1, c2, _ = st.columns([1.2, 1.2, 1.6])
    if c1.button("Try a scam example"):
        st.session_state.ad = SCAM
    if c2.button("Try a normal example"):
        st.session_state.ad = REAL
    ad = st.text_area("Job ad", key="ad", height=260, placeholder="Paste the whole ad here, in English")
    if st.button("Check this ad", type="primary"):
        st.session_state.checked = ad
    ad = st.session_state.get("checked", "")
    if ad and ad == st.session_state.get("ad"):
        if len(ad.split()) < MIN_WORDS:
            st.warning(f"Please paste the full ad. I need at least {MIN_WORDS} words to give a useful score.")
        else:
            text = clean(ad)
            p = float(model.predict_proba([text])[0, 1])
            signs = warning_signs(ad)
            st.divider()
            if p >= metrics["threshold_high"]:
                st.error("**High risk.** This ad is written very much like the fake ads in the data.")
            elif p >= metrics["threshold_medium"] or len(signs) >= 2:
                st.warning("**Check carefully.** Some things here look like a scam.")
            else:
                st.success("**No strong signs of a scam.** This does not prove that the ad is real.")

            a, b = st.columns(2)
            a.metric("Model score", f"{min(round(p * 100), 99)} / 100",
                     help="Higher means more like the fake ads. It is not the chance of the ad being fake. "
                          f"95% of real ads score below {metrics['threshold_medium'] * 100:.0f}.")
            b.metric("Warning signs found", len(signs))
            for name, found, advice in signs:
                st.markdown(f"- **{name}** (\"{found.replace('$', chr(92) + '$')}\"). {advice}")

            words = suspicious_words(model, text)
            st.markdown("**Words that pushed the score up**")
            st.markdown(f"<div style='border:1px solid #8884;border-radius:6px;padding:12px'>{highlight(ad, words)}</div>",
                        unsafe_allow_html=True)
            st.caption("Some words only matter because of how the old training ads were written, so use your own judgement.")

with tab_model:
    s = metrics["split_test"]
    naive, honest = s["Random split, raw data"], s["Split by company"]
    a, b = st.columns(2)
    a.metric("Fake ads caught, usual test", f"{naive['recall']:.0%}")
    b.metric("Fake ads caught, honest test", f"{honest['recall']:.0%}")
    st.write(f"The usual way to test is to split the ads randomly. The model then looks great, with {naive['accuracy']:.0%} "
             "accuracy. But scammers post the same ad many times, so the model sees almost the same ads in training and in "
             "the test. When I kept every company and its copied ads on one side only, accuracy stayed at "
             f"{honest['accuracy']:.0%}, but it caught only {honest['recall']:.0%} of the fake ads. Always answering "
             f"\"real\" would already be {metrics['always_real_accuracy']:.0%} accurate, so accuracy is the wrong number here.")
    st.image(str(ROOT / "assets" / "split_test.png"))
    h = metrics["high_risk_cv"]
    st.write(f"With the \"High risk\" level in this app, {h['precision']:.0%} of flagged ads were really fake, and it "
             f"caught {h['recall']:.0%} of all fake ads. So a missing warning does not mean the ad is safe.")
    st.image(str(ROOT / "assets" / "precision_recall.png"), width=520)
    st.write("Words the model uses most:")
    st.image(str(ROOT / "assets" / "top_words.png"))

with tab_about:
    st.write("The ads come from the EMSCAD dataset by the University of the Aegean, published between 2012 and 2014, "
             "mostly from the US and UK. Job scams look different today, especially WhatsApp and Telegram ones, "
             "so treat this as a learning project and not as proof. The warning sign list is my own set of rules "
             "and is not part of the model score.")
    st.write("Text you paste is only used to make the score and is not saved by the app.")
    st.markdown("Made by Pamithu Dulwan. [Code on GitHub](https://github.com/pamithudulwan892-max/fake-job-detector)")
