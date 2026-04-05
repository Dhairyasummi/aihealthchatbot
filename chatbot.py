"""
chatbot.py — Stateless RAG pipeline for the health chatbot.
No conversation history is stored. Each call to answer_query() is independent.
"""

import os
import re
import chromadb
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# ─── Configuration ────────────────────────────────────────────────────────────
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "health_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5                       # how many docs to retrieve
SIMILARITY_THRESHOLD = 0.30     # minimum cosine similarity (0–1 scale inverted)
GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 600
# ──────────────────────────────────────────────────────────────────────────────

# Emergency keywords that should trigger urgent advice
EMERGENCY_KEYWORDS = [
    r"\bheart attack\b",
    r"\bstroke\b",
    r"\bcan'?t breathe\b",
    r"\bcannot breathe\b",
    r"\bdifficulty breathing\b",
    r"\bshortness of breath\b",
    r"\boverdose\b",
    r"\bsuicid\b",
    r"\bself.harm\b",
    r"\bkilling myself\b",
    r"\bchest pain\b",
    r"\bcollapsed\b",
    r"\bunconscious\b",
    r"\bseizure\b",
    r"\banaphylaxis\b",
    r"\bsevere bleeding\b",
    r"\bemergency\b",
    r"\b911\b",
    r"\bhelp me\b",
]

DISCLAIMER = (
    "⚠️ **Medical Disclaimer:** This information is for educational purposes only and is "
    "NOT a substitute for professional medical advice, diagnosis, or treatment. "
    "Always consult a qualified healthcare professional for medical concerns."
)

EMERGENCY_MESSAGE = (
    "🚨 **EMERGENCY ALERT**: Your query suggests a potentially life-threatening situation. "
    "**Please call your local emergency number (e.g., 911 in the US) immediately or go "
    "to the nearest emergency room.** Do not rely on this chatbot in an emergency."
)

# ─── Lazy-loaded singletons ───────────────────────────────────────────────────
_embedding_model: SentenceTransformer | None = None
_chroma_collection = None


def _get_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def _get_collection():
    """Connect to ChromaDB and return the health knowledge collection."""
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _chroma_collection = client.get_collection(name=COLLECTION_NAME)
    return _chroma_collection


def is_emergency(query: str) -> bool:
    """Check if the query contains emergency-related keywords."""
    query_lower = query.lower()
    return any(re.search(pattern, query_lower) for pattern in EMERGENCY_KEYWORDS)


def retrieve_context(query: str) -> list[dict]:
    """
    Embed the query and retrieve the top-k most relevant documents from ChromaDB.
    Returns a list of dicts with 'text' and 'distance' keys.
    Filters out results that are too dissimilar (distance > threshold).
    """
    model = _get_embedding_model()
    collection = _get_collection()

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
        include=["documents", "distances"],
    )

    docs = []
    if results and results["documents"]:
        for doc, dist in zip(results["documents"][0], results["distances"][0]):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity: similarity = 1 - distance/2  (range 0-1)
            similarity = 1.0 - (dist / 2.0)
            if similarity >= SIMILARITY_THRESHOLD:
                docs.append({"text": doc, "similarity": round(similarity, 3)})

    return docs


def build_prompt(query: str, context_docs: list[dict]) -> str:
    """Construct the RAG prompt combining retrieved context and user query."""
    if context_docs:
        context_block = "\n\n---\n\n".join(
            f"[Source {i+1}] {doc['text']}" for i, doc in enumerate(context_docs)
        )
    else:
        context_block = "No relevant health information was found in the knowledge base."

    prompt = f"""You are a knowledgeable and compassionate health information assistant.
Your role is to provide clear, accurate health information STRICTLY based on the context provided below.

RULES:
1. Answer ONLY using the information in the provided context. Do not add outside knowledge.
2. If the context does not contain enough information to answer the question, say so clearly.
3. Be concise but thorough. Use bullet points where helpful.
4. Always remind the user to consult a qualified healthcare professional.
5. Do NOT diagnose, prescribe, or provide personalised medical advice.

--- HEALTH KNOWLEDGE CONTEXT ---
{context_block}
--- END OF CONTEXT ---

User Question: {query}

Answer:"""
    return prompt


def call_llm(prompt: str) -> str:
    """Send the prompt to Groq LLM and return the response text."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return (
            "_⚠️ Groq API key not found. Please set the `GROQ_API_KEY` environment variable "
            "or add it to a `.env` file in the project root._"
        )

    from langchain_core.messages import SystemMessage, HumanMessage

    client = ChatGroq(api_key=api_key, model=GROQ_MODEL, max_tokens=MAX_TOKENS, temperature=0.2)
    messages = [
        SystemMessage(content=(
            "You are a helpful health information assistant. "
            "Answer questions based ONLY on the provided context. "
            "Be factual, concise, and always recommend professional medical consultation."
        )),
        HumanMessage(content=prompt),
    ]
    response = client.invoke(messages)
    return response.content.strip()


def answer_query(query: str) -> dict:
    """
    Main RAG entry point — fully stateless.

    Args:
        query: The user's health question.

    Returns:
        dict with keys:
            - answer (str): LLM-generated response
            - sources (list[dict]): retrieved document snippets with similarity scores
            - is_emergency (bool): whether emergency keywords were detected
            - disclaimer (str): standard medical disclaimer
    """
    query = query.strip()
    if not query:
        return {
            "answer": "Please enter a health question.",
            "sources": [],
            "is_emergency": False,
            "disclaimer": DISCLAIMER,
        }

    emergency = is_emergency(query)
    context_docs = retrieve_context(query)
    prompt = build_prompt(query, context_docs)
    llm_response = call_llm(prompt)

    # Prepend emergency message if triggered
    if emergency:
        llm_response = f"{EMERGENCY_MESSAGE}\n\n---\n\n{llm_response}"

    return {
        "answer": llm_response,
        "sources": context_docs,
        "is_emergency": emergency,
        "disclaimer": DISCLAIMER,
    }


# ─── Quick CLI test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "What are the symptoms of diabetes?",
        "How is hypertension treated?",
        "I think I'm having a heart attack",
    ]
    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        result = answer_query(q)
        print(f"🚨 Emergency: {result['is_emergency']}")
        print(f"📄 Sources retrieved: {len(result['sources'])}")
        print(f"💬 Answer:\n{result['answer']}")
        print(f"\n{result['disclaimer']}")
