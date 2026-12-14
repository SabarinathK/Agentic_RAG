# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation, commonly called RAG, is a technique that gives a large language model access to external information. Instead of relying only on what the model memorized during training, a RAG system retrieves relevant documents from a knowledge base and includes them in the prompt, so the model can answer questions grounded in that evidence and cite its sources.

A typical RAG pipeline has two phases. In the offline indexing phase, documents are loaded, split into chunks, embedded into vectors, and stored in a vector database such as Chroma or FAISS. In the online query phase, the user's question is embedded, the most similar chunks are retrieved by vector similarity search, and those chunks are passed to the LLM as context for generation.

Naive RAG can retrieve irrelevant chunks, which leads to poor answers. Agentic RAG fixes this by adding an agent layer (for example with LangGraph) that grades retrieved documents for relevance, rewrites the query when nothing relevant is found, retries retrieval, and only then generates an answer. This corrective loop makes answers more accurate and lets the system say "I don't know" instead of hallucinating.

Embeddings convert text into vectors that capture meaning, so semantically similar texts are close together in vector space. Chunk size and overlap, the choice of embedding model, and the number of retrieved documents (top-k) all affect retrieval quality.
