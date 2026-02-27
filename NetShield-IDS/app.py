import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

st.set_page_config(page_title="NetShield IDS")

def process(df, robust, test=False):
    d = df.copy()
    ids = ["IP_src", "IP_dst", "Ether_src", "Ether_dst", "sport", "dport"]
    
    if test and not robust:
        g = np.random.default_rng(42)
        for c in [i for i in ids if i in d.columns]:
            d[c] = g.permutation(d[c].values)

    if robust:
        f = ["pck_size", "IP_len", "IP_ttl", "TCP_window", "TCP_flags", "UDP_len"]
        v = [i for i in f if i in d.columns]
        d = d[v] if v else d.drop(columns=[i for i in ids if i in d.columns], errors="ignore")

    return d.apply(pd.to_numeric, errors="coerce").fillna(0)

def sampler(df):
    if "Label" not in df.columns: return df
    a = df[df["Label"] == 1]
    n = df[df["Label"] == 0]
    if a.empty or n.empty: return df
    return pd.concat([a, n.sample(min(len(n), len(a)*2), random_state=42)]).sample(frac=1, random_state=42)

st.title("NetShield Auditor")

u1 = st.file_uploader("Upload Train (IoTNI)", type="csv")
u2 = st.file_uploader("Upload Test (Kitsune)", type="csv")

if u1 and u2:
    df1 = sampler(pd.read_csv(u1))
    df2 = sampler(pd.read_csv(u2))
    
    if st.button("Run Audit"):
        with st.spinner("Running..."):
            yt = df1["Label"]
            yv = df2["Label"]

            xt1 = process(df1, False)
            m1 = RandomForestClassifier(n_estimators=100, random_state=42).fit(xt1, yt)
            xv1 = process(df2, False, True).reindex(columns=xt1.columns, fill_value=0)
            res1 = balanced_accuracy_score(yv, m1.predict(xv1))

            xt2 = process(df1, True)
            m2 = RandomForestClassifier(n_estimators=100, random_state=42).fit(xt2, yt)
            xv2 = process(df2, True).reindex(columns=xt2.columns, fill_value=0)
            res2 = balanced_accuracy_score(yv, m2.predict(xv2))

            if not os.path.exists("models"): os.makedirs("models")
            joblib.dump(m1, "models/biased.pkl")
            joblib.dump(m2, "models/robust.pkl")

            st.write(f"Biased: {res1:.2%}")
            st.write(f"Robust: {res2:.2%}")

            if res1 < res2: st.success("Robustness Confirmed")
            
            log = f"NetShield Report\nBiased: {res1}\nRobust: {res2}"
            st.download_button("Download txt", log, "result.txt")