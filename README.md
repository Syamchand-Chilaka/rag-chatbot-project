# AI-Powered Customer Support Chatbot with RAG

A Retrieval-Augmented Generation (RAG) chatbot built with LangChain, ChromaDB, and local LLMs to answer customer support questions using historical ticket data.

##  Features

- **RAG Pipeline**: Retrieves relevant context from 8,000+ customer support tickets before generating answers
- **Local LLM**: Uses Ollama with Llama 3.2 - runs completely free on your laptop
- **Vector Search**: ChromaDB for efficient semantic search with HuggingFace embeddings
- **Zero Cost**: 100% free - no API keys required

##  Tech Stack

- **LangChain**: Orchestration framework for LLM applications
- **Ollama**: Local LLM inference (Llama 3.2)
- **ChromaDB**: Vector database for document storage and retrieval
- **HuggingFace Transformers**: Free sentence embeddings (all-MiniLM-L6-v2)
- **Python 3.13+**: Core language

##  Architecture

