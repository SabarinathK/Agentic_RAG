"""
Agentic RAG in ONE file — read it top to bottom.

The agent first decides (this is what makes it "agentic", not plain RAG):

    0. decide          does this question even need my documents?
                       no  -> answer directly (greeting, maths, chat)
                       yes -> search, using HYBRID search
                                (vector search + BM25 keyword search, merged)
    1. retrieve        hybrid-search your documents for the question
    2. grade           ask the LLM: "are these documents actually relevant?"
    3. rewrite + retry if nothing is relevant, rewrite the question and
                       search again (max 2 times)
    4. generate        answer using only the relevant documents

Run:
    uv run python main.py "What is LangGraph?"
    uv run python main.py                      (interactive mode)
"""

import os
import re
import sys
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi  # classic keyword search (for hybrid search)

try:  # Windows console fix (Jupyter replaces stdout, so guard it)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

# --------------------------------------------------------------------------
# 1. Settings — change these numbers to experiment
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent      # folder containing this file
load_dotenv(BASE_DIR / ".env")        # reads GROQ_API_KEY, GOOGLE_API_KEY, QDRANT_URL, QDRANT_API_KEY from .env

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # Groq-hosted model
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2-preview")
QDRANT_URL = os.getenv("QDRANT_URL") or "http://localhost:6333"  # local Qdrant Docker
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "docs")
DATA_DIR = BASE_DIR / "data" / "sample_docs"  # put .txt / .md / .pdf files here
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))       # max characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150)) # overlap so ideas are not cut in half
TOP_K = int(os.getenv("TOP_K", 4))                   # how many chunks to retrieve
MAX_REWRITES = int(os.getenv("MAX_REWRITES", 2))     # how many times the agent may retry

# These are created once in setup() and used by the graph nodes below.
llm = None
retriever = None     # Qdrant vector search
chunks = []          # all chunks (needed for keyword search)
bm25_index = None    # BM25 keyword search index over the same chunks


# --------------------------------------------------------------------------
# 2. Gemini semantic embeddings (GoogleGenerativeAIEmbeddings)
# --------------------------------------------------------------------------
def build_embeddings():
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not google_api_key:
        raise SystemExit(
            "GOOGLE_API_KEY is missing. Add it to .env "
            "(get a key at https://aistudio.google.com/apikey)."
        )
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=google_api_key,
    )


# --------------------------------------------------------------------------
# 3. Load documents, split into chunks, store them in Qdrant (vector DB)
# --------------------------------------------------------------------------
def load_documents():
    docs = []
    for glob, loader_cls, kwargs in [
        ("**/*.txt", TextLoader, {"encoding": "utf-8"}),
        ("**/*.md", TextLoader, {"encoding": "utf-8"}),
        ("**/*.pdf", PyPDFLoader, {}),
    ]:
        docs.extend(
            DirectoryLoader(
                str(DATA_DIR),
                glob=glob,
                loader_cls=loader_cls,
                loader_kwargs=kwargs,
            ).load()
        )
    return docs


def tokenize(text):
    """Text -> list of words. Used by BM25 keyword search."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vectorstore():
    global chunks, bm25_index

    qdrant_url = os.getenv("QDRANT_URL") or QDRANT_URL
    qdrant_api_key = os.getenv("QDRANT_API_KEY") or None

    documents = load_documents()
    if not documents:
        raise SystemExit(f"No .txt/.md/.pdf files found in {DATA_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)
    print(f"Loaded {len(documents)} file(s) -> {len(chunks)} chunks")

    embeddings = build_embeddings()

    # Hybrid search = vector search (Qdrant, below) PLUS keyword search
    # (BM25 here). Vector finds similar *meaning*, BM25 finds exact
    # *keywords* (names, codes, rare words vectors can miss).
    bm25_index = BM25Okapi([tokenize(c.page_content) for c in chunks])
    print(f"Hybrid search ready: Qdrant ({qdrant_url}) + BM25 (keyword)")

    try:
        return QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            url=qdrant_url,
            api_key=qdrant_api_key,
            collection_name=QDRANT_COLLECTION,
            force_recreate=True,
        )
    except Exception as exc:
        if "connection" in str(exc).lower() or "refused" in str(exc).lower():
            raise SystemExit(
                f"Could not connect to Qdrant at {qdrant_url}.\n"
                "Start Qdrant Docker with:\n"
                "  docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant"
            ) from exc
        raise


def setup():
    """Create the LLM (Groq) and the retriever. Called once at startup."""
    global llm, retriever

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit(
            "GROQ_API_KEY is missing. Copy .env.example to .env and put "
            "your key from https://console.groq.com/keys inside it.")

    llm = ChatGroq(model=GROQ_MODEL, temperature=0, groq_api_key=api_key)
    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    print(f"Model: {GROQ_MODEL}\n")


# --------------------------------------------------------------------------
# 4. The agent's memory (state) — everything the nodes pass to each other
# --------------------------------------------------------------------------
class State(TypedDict):
    question: str            # the question we are currently searching with
    original_question: str   # what the user actually asked (never changes)
    needs_retrieval: bool    # step 0 verdict: search documents or answer directly?
    documents: list          # chunks found by retrieve, kept by grade
    generation: str          # the final answer
    attempts: int            # how many rewrites we already did


class Grade(BaseModel):
    """The LLM's grading answer for ONE document."""
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the document helps answer the question, else 'no'")


class RoutingDecision(BaseModel):
    """Step 0 verdict: do we need to search the documents at all?"""
    needs_retrieval: Literal["yes", "no"] = Field(
        description="'yes' if the question needs information from documents, "
                    "'no' if it can be answered directly (greeting, maths, chat)")


# --------------------------------------------------------------------------
# 5. The agent steps (nodes)
# --------------------------------------------------------------------------
def decide(state: State):
    """Step 0: does this question need document search at all?

    "Hi!", "thanks", "what is 2+2?" -> no search, answer directly.
    "What is LangGraph?"             -> yes, search the documents.
    Unsure -> search (grounded answers are safer than guessing).
    """
    decider = llm.with_structured_output(RoutingDecision)
    verdict = decider.invoke([
        SystemMessage(content="You decide if a question needs searching "
                    "documents. Answer 'yes' if it asks about a topic or "
                    "fact that should be answered from documents. Answer "
                    "'no' if it is a greeting, small talk, simple maths, "
                    "or general chat needing no documents. When unsure, "
                    "answer 'yes'."),
        HumanMessage(content=state["original_question"]),
    ])
    needed = verdict.needs_retrieval == "yes"
    print(f"  [decide]   needs documents? "
          f"{'YES -> search' if needed else 'NO -> answer directly'}")
    return {"needs_retrieval": needed}


def answer_directly(state: State):
    """No search needed: the LLM just answers the chat question."""
    answer = llm.invoke([
        SystemMessage(content="You are a friendly assistant. Answer "
                              "directly and briefly."),
        HumanMessage(content=state["original_question"]),
    ])
    print("  [direct]   answered without searching documents")
    return {"generation": answer.content}


def retrieve(state: State):
    """Step 1: HYBRID search — vector search + keyword search, merged.

    - vector search (Qdrant) finds chunks with similar *meaning*
    - BM25 keyword search finds chunks with the exact *words*
    Merging both catches good chunks that either method alone can miss.
    """
    print(f"  [retrieve] hybrid searching for: {state['question']}")
    vector_docs = retriever.invoke(state["question"])
    keyword_docs = bm25_index.get_top_n(
        tokenize(state["question"]), chunks, n=TOP_K)

    merged, seen = [], set()
    for doc in vector_docs + keyword_docs:   # merge, drop duplicates
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            merged.append(doc)
    print(f"  [retrieve] vector {len(vector_docs)} + keyword "
          f"{len(keyword_docs)} -> {len(merged)} unique chunk(s)")
    return {"documents": merged}


def grade_documents(state: State):
    """Step 2: keep only chunks the LLM says are relevant."""
    grader = llm.with_structured_output(Grade)
    relevant = []
    for doc in state["documents"]:
        verdict = grader.invoke([
            SystemMessage(content="You grade whether a document is relevant "
                                  "to a question. Answer yes or no."),
            HumanMessage(content=f"Question: {state['question']}\n\n"
                                 f"Document:\n{doc.page_content[:2000]}"),
        ])
        if verdict.binary_score == "yes":
            relevant.append(doc)
    print(f"  [grade]    kept {len(relevant)}/{len(state['documents'])} chunk(s)")
    return {"documents": relevant}


def rewrite_question(state: State):
    """Step 3: no relevant chunk -> rewrite the question and try again."""
    answer = llm.invoke([
        SystemMessage(content="Rewrite the question so vector search finds "
                              "better documents: standalone, add keywords "
                              "and synonyms. Reply with ONLY the new question."),
        HumanMessage(content=state["question"]),
    ])
    new_question = answer.content.strip()
    print(f"  [rewrite]  new question: {new_question}")
    return {"question": new_question, "attempts": state["attempts"] + 1}


def generate(state: State):
    """Step 4: write the final answer from the relevant chunks only."""
    context = "\n\n---\n\n".join(
        f"[{i + 1}] (source: {d.metadata['source']})\n{d.page_content}"
        for i, d in enumerate(state["documents"])
    ) or "(no relevant documents found)"

    answer = llm.invoke([
        SystemMessage(content="Answer the question using ONLY the context "
                              "below. Cite sources like [1]. If the context "
                              f"does not contain the answer, say you don't know."
                              f"\n\nContext:\n{context}"),
        HumanMessage(content=state["original_question"]),
    ])
    print("  [generate] done")
    return {"generation": answer.content}


# --------------------------------------------------------------------------
# 6. The decisions between steps
# --------------------------------------------------------------------------
def route_after_decide(state: State):
    """After step 0: search documents, or answer directly?"""
    return "retrieve" if state["needs_retrieval"] else "answer_directly"


def route_after_grading(state: State):
    if state["documents"]:
        return "generate"                 # we have evidence -> answer
    if state["attempts"] >= MAX_REWRITES:
        return "generate"                 # no retries left -> answer anyway
    return "rewrite_question"             # nothing relevant -> try again


# --------------------------------------------------------------------------
# 7. Wire the steps into a graph (LangGraph)
# --------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(State)
    graph.add_node("decide", decide)
    graph.add_node("answer_directly", answer_directly)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("rewrite_question", rewrite_question)
    graph.add_node("generate", generate)

    graph.add_edge(START, "decide")
    graph.add_conditional_edges(
        "decide", route_after_decide,
        {"retrieve": "retrieve", "answer_directly": "answer_directly"})
    graph.add_edge("answer_directly", END)   # direct path skips all search
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents", route_after_grading,
        {"generate": "generate", "rewrite_question": "rewrite_question"})
    graph.add_edge("rewrite_question", "retrieve")  # <-- the loop!
    graph.add_edge("generate", END)

    return graph.compile()


# --------------------------------------------------------------------------
# 8. Ask the agent one question
# --------------------------------------------------------------------------
def ask(app, question):
    result = app.invoke({
        "question": question,
        "original_question": question,
        "needs_retrieval": False,   # filled in by the decide step
        "documents": [],
        "generation": "",
        "attempts": 0,
    })

    print(f"\nANSWER: {result['generation']}\n")
    for i, doc in enumerate(result["documents"], 1):
        print(f"  [{i}] {doc.metadata['source']}")
    print()
    return result


def build_app():
    """Entry point for LangGraph Studio (`uvx langgraph dev` calls this).

    Studio loads the graph ONCE when the server starts — after editing
    nodes/edges you must restart the server to see the new graph.
    """
    setup()
    return build_graph()


# --------------------------------------------------------------------------
# 9. Run it
# --------------------------------------------------------------------------
def main():
    setup()
    app = build_graph()

    if len(sys.argv) > 1:                      # uv run python main.py "question?"
        ask(app, " ".join(sys.argv[1:]))
        return

    print("Ask a question (Ctrl-C to exit):")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question:
            ask(app, question)


if __name__ == "__main__":
    main()
