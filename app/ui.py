# app/ui.py
import streamlit as st, requests

st.title("🔮 Local LLM Playground")
prompt = st.text_area("Your prompt")
if st.button("Generate"):
    with st.spinner("Thinking..."):
        r = requests.post("http://127.0.0.1:8000/generate", json={"prompt": prompt}).json()
    st.success(f"⏱ {r['latency']:.2f}s")
    st.write(r["response"])
