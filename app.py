# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
import io

st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")

# --- Load data (cached so reload is faster) ---
@st.cache_data
def load_data(path="metadata.csv", nrows=None):
    try:
        df = pd.read_csv(path, nrows=nrows)
    except FileNotFoundError:
        st.error(f"File not found: {path}. Put metadata.csv in the same folder as this app.")
        return None
    return df

df = load_data("metadata.csv")

if df is None:
    st.stop()  # stop the app when dataset is missing

# --- Basic cleaning / helpful columns ---
if "publish_time" in df.columns:
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    df["year"] = df["publish_time"].dt.year
else:
    df["year"] = pd.NA

# Ensure title exists
if "title" not in df.columns:
    df["title"] = ""

# Sidebar: filters
st.sidebar.header("Filters")
min_year = int(df["year"].min()) if pd.api.types.is_numeric_dtype(df["year"]) and df["year"].notna().any() else 2019
max_year = int(df["year"].max()) if pd.api.types.is_numeric_dtype(df["year"]) and df["year"].notna().any() else 2022
year_range = st.sidebar.slider("Year range", min_year, max_year, (min_year, max_year))

# Journal selection (top values shown in choices)
journal_choices = df["journal"].fillna("Unknown").value_counts().index.tolist()
selected_journals = st.sidebar.multiselect("Journals (empty = all)", options=journal_choices, default=journal_choices[:5])

# Performance: sample toggle for large files
use_sample = st.sidebar.checkbox("Use sample (faster for big files)", value=True)
sample_size = st.sidebar.slider("Sample size", min_value=100, max_value=2000, value=500) if use_sample else None

# Apply filters
filtered = df.copy()
if pd.api.types.is_numeric_dtype(filtered["year"]):
    filtered = filtered[(filtered["year"] >= year_range[0]) & (filtered["year"] <= year_range[1])]
if selected_journals:
    filtered = filtered[filtered["journal"].fillna("Unknown").isin(selected_journals)]
if use_sample and len(filtered) > (sample_size or 0):
    filtered = filtered.sample(n=min(sample_size, len(filtered)), random_state=1)

# --- Page layout ---
st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research metadata")

c1, c2, c3 = st.columns(3)
c1.metric("Papers (filtered)", len(filtered))
c2.metric("Unique Journals (filtered)", int(filtered["journal"].nunique()))
if "year" in filtered.columns and filtered["year"].notna().any():
    c3.metric("Year range (filtered)", f"{int(filtered['year'].min())} — {int(filtered['year'].max())}")
else:
    c3.metric("Year range (filtered)", "N/A")

# --- Publications per year plot ---
st.subheader("Publications by Year (filtered)")
if "year" in filtered.columns and filtered["year"].notna().any():
    year_counts = filtered["year"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9,3))
    year_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of papers")
    ax.set_xticklabels([str(int(x)) for x in year_counts.index], rotation=0)
    st.pyplot(fig)
else:
    st.write("No publish_time/year data available to plot.")

# --- Top journals ---
st.subheader("Top Journals (filtered)")
top_journals = filtered["journal"].value_counts().head(10)
if not top_journals.empty:
    fig2, ax2 = plt.subplots(figsize=(9,3))
    top_journals.plot(kind="barh", ax=ax2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Number of papers")
    st.pyplot(fig2)
else:
    st.write("No journal info available.")

# --- Word cloud of titles ---
st.subheader("Word Cloud — Titles (filtered)")
titles_text = " ".join(filtered["title"].dropna().astype(str).tolist())
if titles_text.strip():
    wc = WordCloud(width=900, height=300, stopwords=STOPWORDS, background_color="white").generate(titles_text)
    fig3, ax3 = plt.subplots(figsize=(12,3))
    ax3.imshow(wc, interpolation="bilinear")
    ax3.axis("off")
    st.pyplot(fig3)
else:
    st.write("No titles available to build a word cloud.")

# --- Data sample table ---
st.subheader("Sample of the filtered data")
show_cols = [c for c in ["title", "authors", "journal", "publish_time", "year"] if c in filtered.columns]
st.dataframe(filtered[show_cols].head(100))

# --- Download filtered data ---
csv = filtered.to_csv(index=False)
st.download_button("Download filtered CSV", csv, file_name="filtered_metadata.csv", mime="text/csv")

# --- small helpful message ---
st.write("Tip: change filters in the sidebar; the app will auto-reload when you save changes to this file.")
