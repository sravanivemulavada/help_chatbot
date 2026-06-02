import os

from langchain.memory import ConversationBufferMemory
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

MODEL_NAME = "llama3:8b"  # change if needed

# Path to PDF for RAG (relative to project root or absolute)
PDF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "1.pdf")
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_1pdf")

# LangChain Ollama client (used when using ConversationBufferMemory)
_llm = None
_rag_retriever = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = ChatOllama(model=MODEL_NAME, temperature=0)
    return _llm


def create_memory():
    """Create a new ConversationBufferMemory that keeps full chat history."""
    return ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
    )


def get_rag_retriever(k: int = 4):
    """
    Load 1.pdf, chunk it, embed with Ollama, store in Chroma (persisted).
    Returns a retriever for RAG. Uses cached retriever or existing Chroma DB if present.
    """
    global _rag_retriever
    if _rag_retriever is not None:
        return _rag_retriever
    embeddings = OllamaEmbeddings(model=MODEL_NAME)
    # Reuse existing Chroma DB if it exists (avoids re-embedding on every run)
    if os.path.isdir(CHROMA_PERSIST_DIR) and os.listdir(CHROMA_PERSIST_DIR):
        vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embeddings,
        )
    else:
        if not os.path.isfile(PDF_PATH):
            raise FileNotFoundError(f"RAG PDF not found: {PDF_PATH}")
        loader = PyPDFLoader(PDF_PATH)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200,
            length_function=len,
        )
        splits = text_splitter.split_documents(docs)
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        vectorstore.persist()
    _rag_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return _rag_retriever


def chat_with_rag(
    user_input: str,
    memory: ConversationBufferMemory,
    retriever,
    stream: bool = True,
) -> str:
    """
    RAG: retrieve relevant chunks from the PDF, then answer using LLM with that context.
    """
    llm = _get_llm()
    docs = retriever.invoke(user_input)
    context = "\n\n".join(doc.page_content for doc in docs)
    system_content = (
        "You are a helpful AI assistant. Answer based on the following context from the document. "
        "If the context does not contain relevant information, say so and answer generally.\n\n"
        "Context:\n" + (context or "(No relevant context found.)")
    )
    history = memory.load_memory_variables({})["chat_history"]
    messages = (
        [SystemMessage(content=system_content)]
        + list(history)
        + [HumanMessage(content=user_input)]
    )
    if stream:
        full_reply = ""
        for chunk in llm.stream(messages):
            if chunk.content:
                print(chunk.content, end="", flush=True)
                full_reply += chunk.content
        print()
    else:
        response = llm.invoke(messages)
        full_reply = response.content if hasattr(response, "content") else str(response)
    memory.save_context({"input": user_input}, {"output": full_reply})
    return full_reply


def chat_with_memory(user_input: str, memory: ConversationBufferMemory, stream: bool = True) -> str:
    """
    Send user message to Ollama with full conversation history from memory.
    Updates memory with the new turn and returns the assistant reply.
    """
    llm = _get_llm()
    history = memory.load_memory_variables({})["chat_history"]
    messages = [SystemMessage(content="You are a helpful AI assistant.")] + list(history) + [HumanMessage(content=user_input)]

    if stream:
        full_reply = ""
        for chunk in llm.stream(messages):
            if chunk.content:
                print(chunk.content, end="", flush=True)
                full_reply += chunk.content
        print()
    else:
        response = llm.invoke(messages)
        full_reply = response.content if hasattr(response, "content") else str(response)

    memory.save_context({"input": user_input}, {"output": full_reply})
    return full_reply


def main():
    print("🤖 Ollama Terminal Chatbot with ConversationBufferMemory (type 'exit' to quit)\n")
    memory = create_memory()

    while True:

        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        print("\nBot: ", end="")
        chat_with_memory(user_input, memory, stream=True)


if __name__ == "__main__":
    main()
    retriever = get_rag_retriever()
print("ChromaDB created successfully")
