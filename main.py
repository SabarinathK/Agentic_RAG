# 1. PDF extractor & text chunking
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 2. Embeddings & Qdrant hybrid vector DB
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models

# 3. LLM & structured output
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

# 4. Agent workflow graph (LangGraph)
from langgraph.graph import END, START, StateGraph

# 5. Config & standard library
import os
import sys
from pathlib import Path
from typing import Literal, TypedDict
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env", override=True)

PDF_PATH = BASE_DIR / "data" / "sample_docs" / "company_handbook.pdf"
QDRANT_URL = os.getenv("QDRANT_URL") or "http://localhost:6333"
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "docs")
TOP_K = int(os.getenv("TOP_K", 4))
MAX_REWRITES = int(os.getenv("MAX_REWRITES", 2))

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(
    model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-2-preview")
)
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
if not client.collection_exists(QDRANT_COLLECTION):
    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=models.VectorParams(
            size=len(embeddings.embed_query("test")),
            distance=models.Distance.COSINE,
        ),
        sparse_vectors_config={
            "langchain-sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )

vectorstore = QdrantVectorStore(
    client=client,
    collection_name=QDRANT_COLLECTION,
    embedding=embeddings,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID,
)
if client.count(QDRANT_COLLECTION).count == 0:
    docs = PyPDFLoader(str(PDF_PATH)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("CHUNK_SIZE", 800)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 150)),
    ).split_documents(docs)
    vectorstore.add_documents(chunks)

retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

class State(TypedDict):
    question: str
    original_question: str
    needs_retrieval: bool
    documents: list
    generation: str
    attempts: int


class YesNo(BaseModel):
    answer: Literal["yes", "no"] = Field(description="Reply 'yes' or 'no'")


structured_llm = llm.with_structured_output(YesNo)


def decide(state: State):
    verdict = structured_llm.invoke(
        f"""Does this question need searching documents? Reply 'yes' or 'no'.

Question: {state['original_question']}"""
    )
    return {"needs_retrieval": verdict.answer == "yes"}


def answer_directly(state: State):
    res = llm.invoke(f"""You are a friendly assistant. Answer briefly.

Question: {state['original_question']}""")
    return {"generation": res.content}


def retrieve(state: State):
    return {"documents": retriever.invoke(state["question"])}


def grade_documents(state: State):
    relevant = []
    for doc in state["documents"]:
        verdict = structured_llm.invoke(
            f"""Is this document relevant to the question? Reply 'yes' or 'no'.

Question: {state['question']}

Document:
{doc.page_content[:2000]}"""
        )
        if verdict.answer == "yes":
            relevant.append(doc)
    return {"documents": relevant}


def rewrite_question(state: State):
    res = llm.invoke(
        f"""Rewrite the question with better keywords for search. Reply with ONLY the new question.

Question: {state['question']}"""
    )
    return {"question": res.content.strip(), "attempts": state["attempts"] + 1}


def generate(state: State):
    context = (
        "\n\n---\n\n".join(
            f"[{i + 1}] ({d.metadata['source']})\n{d.page_content}"
            for i, d in enumerate(state["documents"])
        )
        or "(no relevant documents found)"
    )
    res = llm.invoke(
        f"""Answer using ONLY the context below and cite [1], [2], etc. If not found, say you don't know.

Context:
{context}

Question: {state['original_question']}"""
    )
    return {"generation": res.content}


def route_after_decide(state: State):
    return "retrieve" if state["needs_retrieval"] else "answer_directly"


def route_after_grading(state: State):
    if state["documents"] or state["attempts"] >= MAX_REWRITES:
        return "generate"
    return "rewrite_question"


graph = StateGraph(State)
graph.add_node("decide", decide)
graph.add_node("answer_directly", answer_directly)
graph.add_node("retrieve", retrieve)
graph.add_node("grade_documents", grade_documents)
graph.add_node("rewrite_question", rewrite_question)
graph.add_node("generate", generate)

graph.add_edge(START, "decide")
graph.add_conditional_edges(
    "decide",
    route_after_decide,
    {"retrieve": "retrieve", "answer_directly": "answer_directly"},
)
graph.add_edge("answer_directly", END)
graph.add_edge("retrieve", "grade_documents")
graph.add_conditional_edges(
    "grade_documents",
    route_after_grading,
    {"generate": "generate", "rewrite_question": "rewrite_question"},
)
graph.add_edge("rewrite_question", "retrieve")
graph.add_edge("generate", END)

app = graph.compile()


def ask(question: str):
    result = app.invoke(
        {
            "question": question,
            "original_question": question,
            "needs_retrieval": False,
            "documents": [],
            "generation": "",
            "attempts": 0,
        }
    )
    print(result["generation"])
    return result["generation"]


def build_app():
    return app


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]))
    else:
        while True:
            try:
                q = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q:
                ask(q)
