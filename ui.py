
import streamlit as st
from chatbot import chat_with_memory, chat_with_rag, create_memory, get_rag_retriever

st.set_page_config(page_title="ChatBot", page_icon="👋")

st.title("Hello, User 👋")
st.write("Welcome to chatbot. Conversation history is kept in memory. **RAG** is enabled: answers use context from **1.pdf**.")

# Persist ConversationBufferMemory and message list per session
if "memory" not in st.session_state:
    st.session_state.memory = create_memory()
if "messages" not in st.session_state:
    st.session_state.messages = []
# Lazy-init RAG retriever (from 1.pdf) on first message
if "rag_retriever" not in st.session_state:
    st.session_state.rag_retriever = None

# Show full conversation history
for msg in st.session_state.messages:
    role = "user" if msg["role"] == "user" else "assistant"
    with st.chat_message(role):
        st.markdown(msg["content"])

message = st.chat_input("Type your message...")

if message:
    st.session_state.messages.append({"role": "user", "content": message})

    with st.chat_message("user"):
        st.markdown(message)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if st.session_state.rag_retriever is None:
                try:
                    st.session_state.rag_retriever = get_rag_retriever(k=4)
                except FileNotFoundError as e:
                    st.warning(str(e) + " Using plain chat for this session.")
                    st.session_state.rag_retriever = False
                if st.session_state.rag_retriever is False:
                    reply = chat_with_memory(message, st.session_state.memory, stream=False)
                else:
                    reply = chat_with_rag(
                        message,
                        st.session_state.memory,
                        st.session_state.rag_retriever,
                        stream=False,
                    )
            elif st.session_state.rag_retriever is False:
                reply = chat_with_memory(message, st.session_state.memory, stream=False)
            else:
                reply = chat_with_rag(
                    message,
                    st.session_state.memory,
                    st.session_state.rag_retriever,
                    stream=False,
                )
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()