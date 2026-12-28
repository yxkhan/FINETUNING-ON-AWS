# ui.py

# Import Streamlit UI library
import streamlit as st

# Import your RAG backend function that performs:
# (1) Retrieval from FAISS
# (2) Builds RAG prompt
# (3) Calls fine-tuned AWS model
from rag_app_backend import generate_answer

# Configure Streamlit page settings
st.set_page_config(page_title="RAG on Fine-tuned Model", layout="centered")

# Main title of the page
st.title("RAG System using Fine-Tuned TinyLlama")

# Input field for user question
question = st.text_input("Enter your question:")

# Button to trigger RAG pipeline
if st.button("Generate Answer"):

    # Simple guard to avoid empty prompt calls
    if not question.strip():
        st.warning("Please enter a question.")
    else:

        # Show a spinner while RAG logic runs
        with st.spinner("Running RAG pipeline..."):
            response = generate_answer(question)   # returns dict: {question, context, answer}

        # -----------------------------
        # Display Retrieved Context
        # -----------------------------
        st.subheader("Retrieved Context")
        st.info(response["context"])  # Only context text

        # -----------------------------
        # Display LLM Final Answer
        # -----------------------------
        st.subheader("LLM Answer")
        
        # ❗ FIXED → You were displaying the entire dict
        # Now we only display the model's final generated answer
        st.success(response["answer"])
