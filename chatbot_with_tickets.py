import pandas as pd
from langchain_ollama import OllamaLLM
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Step 1: Load the customer support tickets CSV
print("Loading customer support tickets dataset...")
df = pd.read_csv("customer_support_tickets.csv")

# Step 2: Create documents from tickets (combine subject + description)
print(f"Processing {len(df)} tickets...")
documents = []
for _, row in df.iterrows():
    # Combine ticket info into a searchable format
    content = f"""
Ticket Type: {row['Ticket Type']}
Subject: {row['Ticket Subject']}
Problem: {row['Ticket Description']}
Product: {row['Product Purchased']}
"""
    if pd.notna(row['Resolution']) and row['Resolution']:
        content += f"Resolution: {row['Resolution']}"

    documents.append(Document(page_content=content))

# Limit to first 1000 tickets for faster processing (you can increase later)
documents = documents[:1000]
print(f"Using {len(documents)} tickets")

# Step 3: Split documents into chunks
text_splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=100)
docs = text_splitter.split_documents(documents)
print(f"Split into {len(docs)} chunks")

# Step 4: Create embeddings
print("Creating embeddings (this may take 2-3 minutes)...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db_tickets"
)

# Step 5: Set up LLM
print("Setting up Ollama LLM...")
llm = OllamaLLM(model="llama3.2", temperature=0)

# Step 6: Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Step 7: Chat loop
print("\n🤖 Customer Support Chatbot (with real ticket data) is ready! Type 'quit' to exit.\n")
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
    prompt = f"""You are a customer support agent. Answer the question based on similar past customer support tickets:

Past Similar Tickets:
{context}

Customer Question: {question}

Provide helpful answer based on how similar issues were handled:"""

    # Get answer from LLM
    answer = llm.invoke(prompt)
    print(f"Chatbot: {answer}\n")
