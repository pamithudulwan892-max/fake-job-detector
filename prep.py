# loads and cleans the job ads, and groups ads that belong together (same company or near copies)
import html
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

URL = ("https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/"
       "resolve/main/fake_job_postings.csv")
RAW = Path(__file__).parent / "data" / "raw.csv"
FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]


def clean(text):
    text = html.unescape(html.unescape(str(text)))
    # links, emails and phones were replaced by unique hashes in the data. each hash can identify
    # one company, so I keep only the fact that something was there
    text = re.sub(r"#?URL_\w+#?|https?://\S+|www\.\S+", " linktoken ", text)
    text = re.sub(r"#?EMAIL_\w+#?|\S+@\S+\.\w+", " emailtoken ", text)
    text = re.sub(r"#?PHONE_\w+#?|\+?\d[\d\s().-]{7,}\d", " phonetoken ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)  # "requiredMust have" -> "required Must have"
    return re.sub(r"\s+", " ", text).strip()


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load():
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, RAW)
    df = pd.read_csv(RAW).fillna("")
    for c in FIELDS:
        df[c] = df[c].map(clean)
    df["text"] = df[FIELDS].agg(" ".join, axis=1).str.strip()
    return df


def dedupe(df):
    return df.loc[~df["text"].map(norm).duplicated()].reset_index(drop=True)


def make_groups(df, similar=0.7):
    """Ads share a group if they have the same company text, the same description, or very similar descriptions."""
    n = len(df)
    rows, cols = [], []
    for c in ["company_profile", "description"]:
        key = df[c].map(norm)
        for idx in key[key.str.len() > 20].groupby(key).groups.values():
            idx = list(idx)
            rows += idx[:-1]
            cols += idx[1:]
    X = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english").fit_transform(df["description"])
    nn = NearestNeighbors(radius=1 - similar, metric="cosine").fit(X)
    for start in range(0, n, 2000):
        near = nn.radius_neighbors(X[start:start + 2000], return_distance=False)
        for i, js in enumerate(near):
            rows += [start + i] * len(js)
            cols += list(js)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(g, directed=False)[1]
