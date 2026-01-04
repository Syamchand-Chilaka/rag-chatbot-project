from langchain_ollama import OllamaLLM
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings

# Step 1: Load your knowledge base
print("Loading documents...")
loader = TextLoader("customer_support_faqs.txt")
documents = loader.load()

# Step 2: Split documents into chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)
print(f"Split into {len(docs)} chunks")

# Step 3: Create FREE embeddings using HuggingFace
print("Creating embeddings (this may take a minute first time)...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# Step 4: Set up FREE local LLM with Ollama
print("Setting up Ollama LLM...")
llm = OllamaLLM(model="llama3.2", temperature=0)

# Step 5: Create retriever
retriever = vectorstore.as_retriever()

# Step 6: Chat loop
print("\n🤖 Customer Support Chatbot is ready! Type 'quit' to exit.\n")
while True:
    question = input("You: ")
    if question.lower() in ['quit', 'exit', 'bye']:
        print("Chatbot: Goodbye!")
        break

    print("Thinking...")
    # Get relevant documents
    relevant_docs = retriever.invoke(question)

    # Build context from retrieved documents
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Create prompt with context
    prompt = f"""Answer the question based only on the provided context:

Context: {context}

Question: {question}

Answer:"""

    # Get answer from LLM
    answer = llm.invoke(prompt)
    print(f"Chatbot: {answer}\n")
