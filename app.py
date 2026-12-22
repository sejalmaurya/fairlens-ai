import streamlit as st
import pandas as pd
from model import load_data,audit
st.set_page_config(page_title="FairLens AI",page_icon="🔍",layout="wide")
st.title("FairLens AI")
st.caption("Interactive fairness and performance audit")
file=st.sidebar.file_uploader("Optional CSV (group, y_true, score)",type="csv")
threshold=st.sidebar.slider("Decision threshold",0.,1.,0.5,0.01)
try:
    data=pd.read_csv(file) if file else load_data()
    metrics,summary=audit(data,threshold)
    for col,(name,val) in zip(st.columns(3),summary.items()):
        col.metric(name.replace("_"," ").title(),f"{val:.1%}" if pd.notna(val) else "Undefined")
    st.subheader("Group comparison")
    st.bar_chart(metrics[["accuracy","positive_rate","tpr","fpr"]])
    st.dataframe(metrics)
    st.download_button("Download audit CSV",metrics.to_csv(),"audit.csv")
    st.info("Differences are descriptive, not causal. Review data quality and group sizes before interpreting.")
except (ValueError,TypeError) as e:
    st.error(str(e))
