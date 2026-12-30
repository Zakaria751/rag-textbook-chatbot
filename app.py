"""
Part 3 (Salma): the graphical user interface.
Run with:  streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from generation import answer_question, load_llm
from indexing import build_vector_store, load_embedding_model

st.set_page_config(page_title="Textbook Chapter Chatbot", page_icon="📘")
st.title("📘 Textbook Chapter Chatbot")


@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embeddings():
    return load_embedding_model()


def show_references(references):
    if references:
        with st.expander("Supporting references"):
            for ref in references:
                st.markdown(f"**[{ref['number']}] PDF page {ref['page']}**")
                st.text(ref["text"])


# 1. Upload a textbook chapter
uploaded = st.sidebar.file_uploader("Upload a textbook chapter (PDF)", type="pdf")
if uploaded is None:
    st.info("Upload a textbook chapter from the sidebar to start.")
    st.stop()

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it to the .env file and restart the app.")
    st.stop()

if st.session_state.get("file_id") != uploaded.file_id:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        pdf_path = os.path.join(folder, "chapter.pdf")
        with open(pdf_path, "wb") as file:
            file.write(uploaded.getvalue())
        try:
            with st.spinner("Reading and indexing the chapter..."):
                st.session_state.store = build_vector_store(pdf_path, get_embeddings())
        except Exception as error:
            st.error(f"This PDF could not be processed: {error}")
            st.stop()
    st.session_state.file_id = uploaded.file_id
    st.session_state.messages = []      # a new chapter starts a new conversation

st.sidebar.success(f"Ready: {uploaded.name}")

# 2. Show the conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_references(message.get("references"))

# 3. Ask a question, then show the answer and its references
question = st.chat_input("Ask a question about the chapter")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the chapter..."):
                answer, references = answer_question(
                    st.session_state.store, load_llm(), question, st.session_state.messages
                )
        except Exception as error:
            st.error(f"The language model could not be reached: {error}")
            st.stop()
        st.markdown(answer)
        show_references(references)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "references": references},
    ]
