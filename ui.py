import streamlit as st
from chatbot import chat_with_ollama
st.title("Hello, Chikki!")
st.write("Welcome to your first Streamlit application.")

name = st.text_input("Enter your name:")

if name:
    st.success(f"Hello, {name}! 👋")

    llm_response = chat_with_ollama([
        {"role": "user", "content": name}
    ])

    st.write("### LLM Response")
    st.write(llm_response)

   