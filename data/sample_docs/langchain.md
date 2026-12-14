# LangChain

LangChain is a framework for developing applications powered by large language models. It provides composable abstractions for common building blocks: chat models, embeddings, prompts, document loaders, text splitters, vector stores, retrievers, and output parsers.

In a RAG application with LangChain, documents are typically loaded with document loaders, split into chunks with a text splitter such as RecursiveCharacterTextSplitter, embedded with an embedding model, and stored in a vector store. At query time a retriever fetches the most relevant chunks for the user's question, and a prompt template combines those chunks with the question before sending everything to a chat model.

LangChain models implement common interfaces: chat models expose invoke, stream, and batch methods, and embeddings expose embed_query and embed_documents. This uniformity lets you swap providers — for example Groq or a local model — by changing one line of configuration.

LangChain chains compose components using the pipe operator. LangGraph, built by the same team, complements LangChain chains when an application needs loops, branching, persistence, or fine-grained control over execution flow.
