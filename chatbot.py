import requests
import json

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3"  # change if needed


def chat_with_ollama(messages):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "messages": messages,
            "stream": True
        },
        stream=True
    )

    full_reply = ""

    for line in response.iter_lines():
        if line:
            data = json.loads(line.decode("utf-8"))

            if "message" in data:
                content = data["message"].get("content", "")
                print(content, end="", flush=True)
                full_reply += content

    print()
    return full_reply


messages = []

print("Chatbot started. Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    messages.append({
        "role": "user",
        "content": user_input
    })

    print("Bot: ", end="")
    reply = chat_with_ollama(messages)

    messages.append({
        "role": "assistant",
        "content": reply
    })