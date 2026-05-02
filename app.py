
import streamlit as st
from rag import build_vector_store, ask_question, generate_quiz

st.set_page_config(page_title="AI Study Buddy", page_icon="📚", layout="wide")
st.title("📚 AI Study Buddy for HEC Students")
st.caption("Upload any course PDF and ask questions in English or Urdu")

with st.sidebar:
    language = st.radio("Answer Language", ["English", "Urdu"])
    subject  = st.selectbox("Subject Type",
        ["General", "Engineering", "Medical", "Business", "Sciences"])
    st.markdown("---")
    st.markdown("**How it works:** Upload PDF → Ask questions → Get answers with sources")

uploaded = st.file_uploader("Upload your course PDF", type="pdf")

if uploaded:
    if "store" not in st.session_state or st.session_state.filename != uploaded.name:
        with st.spinner("Reading and indexing your PDF..."):
            store, n_chunks = build_vector_store(uploaded.read(), uploaded.name)
            st.session_state.store = store
            st.session_state.filename = uploaded.name
            st.session_state.history = []
            st.session_state.messages = []
        st.success(f"Ready! Indexed {n_chunks} sections from {uploaded.name}")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask anything about your PDF..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = ask_question(
                    st.session_state.store, question,
                    st.session_state.history, language
                )
            st.markdown(answer)
            with st.expander("Source sections used"):
                st.caption(" | ".join(sources))
            if st.button("Quiz Me on This Topic", key=question):
                quiz = generate_quiz(st.session_state.store, question)
                st.markdown("### Quick Quiz")
                st.markdown(quiz)
        st.session_state.history.append({"role": "user", "content": question})
        st.session_state.history.append({"role": "assistant", "content": answer})
