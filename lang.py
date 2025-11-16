from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os
from openai import OpenAI
from typing import TypedDict, List, Any
# from langchain.schema import Document  # or from langchain_core.documents import Document (depends on your version)


# 1️⃣ Load environment variables
load_dotenv()
gemini_key=os.getenv("GEMINI_API_KEY")
client = OpenAI(
    api_key=gemini_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
# 2️⃣ Initialize the Gemini-compatible client via OpenAI API
# client = OpenAI(
#     api_key=os.getenv("GEMINI_API_KEY"),  # best practice: load from .env
#     base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
# )

# 3️⃣ Load your embedding model
model_name = "BAAI/bge-large-en-v1.5"
embeddings = HuggingFaceEmbeddings(model_name=model_name)

# 4️⃣ Connect to Qdrant
vector_db = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url="http://localhost:6333",  # Qdrant Docker/local
    collection_name="bgelarge",
)

# 5️⃣ Create retriever
retriever = vector_db.as_retriever(search_kwargs={"k": 3})
class State(TypedDict):
    question: str
    docs: List
    answer: str

# ---------------------------------------------------------
# 🧩 Step 1: Define Nodes
# ---------------------------------------------------------

def retrieve(state:State):
    """Fetch relevant documents from Qdrant."""
    question = state["question"]
    docs = vector_db.similarity_search(query=question, k=3)
    return {"docs": docs, "question": question}


def answer(state:State):
    """Generate an answer using the Gemini LLM with context."""
    docs = state["docs"]
    question = state["question"]

    # Format context cleanly for the prompt
    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
You are a helpful assistant.
Use ONLY the following context to answer the question.
If the context is insufficient, say 'Not enough information'.

Context:
{context}

Question: {question}
"""

    # ✅ Proper way to invoke Gemini through OpenAI client
    response = client.chat.completions.create(
        model="gemini-2.5-flash",  # or gemini-1.5-pro
        messages=[{"role": "user", "content": prompt}]
    )

    answer_text = response.choices[0].message.content
    return {"answer": answer_text}


# ---------------------------------------------------------
# 🧠 Step 2: Build Graph
# ---------------------------------------------------------

workflow = StateGraph(State)
workflow.add_node("retrieval", retrieve)
workflow.add_node("answer", answer)
workflow.add_edge(START, "retrieval")
workflow.add_edge("retrieval", "answer")
workflow.add_edge("answer", END)

# ---------------------------------------------------------
# 🚀 Step 3: Compile and Run
# ---------------------------------------------------------

graph = workflow.compile()

result = graph.invoke({"question": " tell me about git and version control"})

print("\n✅ Final Answer:\n", result["answer"])
