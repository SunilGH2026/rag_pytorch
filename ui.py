import requests
import streamlit as st
st.title("PyTorch RAG Assistant")
st.caption("Local demo only. No authentication: do not use sensitive data.")
f=st.file_uploader("Document",type=["pdf","txt","md"])
if st.button("Index",disabled=f is None):
    try:
        r=requests.post("http://127.0.0.1:8000/ingest",files={"file":(f.name,f.getvalue())},timeout=240)
        r.raise_for_status();st.success(r.json())
    except requests.RequestException as e: st.error(str(e))
q=st.text_input("Question")
if st.button("Ask",disabled=not q.strip()):
    try:
        r=requests.post("http://127.0.0.1:8000/ask",json={"question":q},timeout=300)
        r.raise_for_status();data=r.json();st.write(data["answer"])
        with st.expander("Sources"):
            for s in data["sources"]: st.write(s)
    except requests.RequestException as e: st.error(str(e))
