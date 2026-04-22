#-----------imports-------------------------
from groq import Groq
from dotenv import load_dotenv
import os
import json
#-----------load environment variables-------------------------
#without this, the API key will not be loaded and the client will not work
load_dotenv()

#------------constants-----------------
MEMORY_FILE = "memory.json"
KNOWLEDGE_FILE = "knowledge.txt"
SYSTEM_PROMPT = "you are a helpful ML teacher. That explains concepts in a simple way, and provides examples when needed ."

#-----------initialize the client-------------------------
client = Groq(
    api_key = os.environ.get("GROQ_API_KEY")
)

#------------Function to load memory---------------
def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            history = json.load(f)
        print(f"📂 Loaded {len(history) - 1} past messages from memory.\n")
        return history
    else:
        print("📂 No memory file found. Starting fresh.\n")
        return [
            {"role": "system",
             "content": SYSTEM_PROMPT
            }
        ]
        

#------------Function to save memory----------------
def save_memory(history):
    with open(MEMORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


#-----------clear history------------------------
def clear_history():
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)
        print("🗑️  Memory cleared. Starting fresh.\n")
    else:
        print("🗑️  No memory file to clear. Already starting fresh.\n")
        
    return [
        {
            "role" : "system",
            "content": SYSTEM_PROMPT
        }
    ]


#--------------chat------------------------
def chat(history, user_input):
      #---add user message to the history---
    history.append({
        "role": "user",
        "content": user_input
    })
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages = history,
        temperature = 0.7,
        max_tokens = 512
    )
    
    reply = response.choices[0].message.content
    
    history.append({
        "role": "assistant",
        "content": reply
    })
    
    save_memory(history)
    
    return history, reply



def main():
    print("=" * 45)
    print("   🤖 Groq Chatbot with Persistent Memory")
    print("=" * 45)
    print("Commands:")
    print("  'quit'    → Exit")
    print("  'clear'   → Wipe memory and start fresh")
    print("  'history' → Show conversation so far")
    print("=" * 45 + "\n")

    # Load history from file (or start fresh if no file)
    history = load_memory()
    
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("👋 Goodbye!")
            break
        elif user_input.lower() == "clear":
            history = clear_history()
            continue
        elif user_input.lower() == "history":
            print("\n── Conversation History ──")
            for msg in history:
                # Skip system message — it's internal
                if msg["role"] == "system":
                    continue
                role = "You" if msg["role"] == "user" else "Bot"
                print(f"{role}: {msg['content'][:80]}") # show first 80 chars
            print("──────────────────────────\n")
            continue
        
        history, reply = chat(history, user_input)
        print(f"Bot: {reply}\n")
        
if __name__ == "__main__":
    main()