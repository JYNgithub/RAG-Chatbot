import gradio as gr
import requests
import json
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document

##########################################################
# Initialization
##########################################################

# KoboldCPP API endpoint
ENDPOINT = "http://127.0.0.1:5001"

# Load Chroma vector store
print("Loading vector store...")
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = Chroma(
    collection_name="main",
    embedding_function=embedding,
    persist_directory='vector_databases/main',
)
dense_retriever = vector_store.as_retriever()

##########################################################
# KoboldCPP API Functions with Streaming
##########################################################

def generate_with_koboldcpp_stream(prompt):
    """Generate text using KoboldCPP API with streaming"""
    payload = {
        "prompt": prompt,
        "use_story": False,
        "use_memory": True,
        "use_authors_note": False,
        "use_world_info": False,
        "max_context_length": 2048,
        "max_length": 350,
        "rep_pen": 1.0,
        "rep_pen_range": 2048,
        "rep_pen_slope": 0.7,
        "temperature": 0.8,
        "tfs": 0.97,
        "top_a": 0.8,
        "top_k": 0,
        "top_p": 0.5,
        "typical": 0.19,
        "sampler_order": [6, 0, 1, 3, 4, 2, 5],
        "singleline": False,
        "frmttriminc": False,
        "frmtrmblln": False,
        "stream": True  # Enable streaming
    }
    
    try:
        print(f"Sending streaming request to KoboldCPP API with prompt...")
        with requests.post(f"{ENDPOINT}/api/extra/generate/stream", json=payload, stream=True) as response:
            response.raise_for_status()
            
            accumulated_text = ""
            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode('utf-8')
                    if decoded_line.startswith('data:'):
                        try:
                            data = json.loads(decoded_line[5:])
                            token = data.get('token', '')
                            accumulated_text += token
                            yield accumulated_text
                        except json.JSONDecodeError:
                            continue
            return accumulated_text.strip()
    except Exception as e:
        print(f"Error with KoboldCPP API: {e}")
        yield "I encountered an error while generating a response."

##########################################################
# Chat Function with Streaming
##########################################################

def chat_with_koboldcpp_stream(message, history):
    user_query = message
    
    # Format chat history
    chat_history_text = ""
    if history:
        for entry in history[-2:]:  # Only keep last two exchanges
            user_msg = entry[0]
            bot_msg = entry[1]
            if user_msg:
                chat_history_text += f"User: {user_msg}\n"
            if bot_msg:
                chat_history_text += f"Assistant: {bot_msg}\n"

    # Perform similarity search on the vector store
    # Load all documents from the vector store for BM25 (only once at startup)
    all_docs = vector_store._collection.get()["documents"]
    metas = vector_store._collection.get()["metadatas"]
    # Reconstruct LangChain Documents
    docs = [Document(page_content=text, metadata=meta) for text, meta in zip(all_docs, metas)]
    # BM25 retriever from documents
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 3  # Top-K
    # Dense retriever from Chroma
    dense_retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    # Combine with EnsembleRetriever
    hybrid_retriever = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )
    # Use hybrid retriever instead of dense-only
    similar_docs = hybrid_retriever.get_relevant_documents(user_query)

    context = "\n\n".join([doc.page_content for doc in similar_docs]) if similar_docs else "No relevant documents found."

    # Construct prompt using the same format as the original code
    full_prompt = f"""
[INST]

<<INSTRUCTIONS>>
You are an AI assistant answering questions ONLY based on the provided context and chat history.
- Answer the question directly and concisely
- If the information needed is not in the context or chat history, must respond ONLY with: "I don't have enough information to answer that."
- If the question is unrelated to the context, must respond ONLY with: "I don't have enough information to answer that."
- If the topic of the user question is not related to the context, must respond ONLY with: "I don't have enough information to answer that."
- Do not use prior knowledge beyond what is provided below
- For follow-up questions, refer to the chat history

<<CONTEXT>>
{context}

<<CHAT_HISTORY>>
{chat_history_text}

<<QUESTION>>
User: {user_query}

[/INST]"""

    print("******************************************************")
    print(f"Prompt used:\n{full_prompt}")  
    print("******************************************************")
    
    # Return the generator function for streaming
    return generate_with_koboldcpp_stream(full_prompt)

##########################################################
# Gradio UI with Streaming
##########################################################

print("Starting Gradio app with streaming...")

# Custom CSS for better streaming appearance
css = """
.typing {
    display: inline-block;
}
.typing-dot {
    height: 7px;
    width: 7px;
    opacity: 0.7;
    margin: 0 1px;
    border-radius: 50%;
    display: inline-block;
    background-color: #555;
    animation: typing-dot 1.5s infinite ease-in-out;
}
.typing-dot:nth-child(1) {
    animation-delay: 0s;
}
.typing-dot:nth-child(2) {
    animation-delay: 0.2s;
}
.typing-dot:nth-child(3) {
    animation-delay: 0.4s;
}
@keyframes typing-dot {
    0% { opacity: 0.3; transform: translateY(0px); }
    50% { opacity: 1; transform: translateY(-3px); }
    100% { opacity: 0.3; transform: translateY(0px); }
}
"""

# Create a custom chatbot with streaming
with gr.Blocks(css=css) as demo:
    gr.Markdown("# KoboldCPP + ChromaDB Chat")
    gr.Markdown("Chat with an AI that retrieves relevant context from ChromaDB and generates responses using KoboldCPP.")
    
    chatbot = gr.Chatbot(
        avatar_images=(
            None, 
            "https://huggingface.co/spaces/gradio/notebook-chat-assistant/raw/main/assistant_avatar.png"
        ),
        height=1200,
    )
    msg = gr.Textbox(label="Ask something", 
                     placeholder="Ask a question...")
    clear = gr.Button("Clear")
    
    def user(user_message, history):
        return "", history + [[user_message, None]]
    
    def bot(history):
        user_message = history[-1][0]
        history[-1][1] = ""
        for response in chat_with_koboldcpp_stream(user_message, history[:-1]):
            history[-1][1] = response
            yield history
    
    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot, chatbot, chatbot
    )
    clear.click(lambda: None, None, chatbot, queue=False)

# Run the app
if __name__ == "__main__":
    demo.launch(share=False)