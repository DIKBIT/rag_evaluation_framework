import os
import yaml
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
# NEW UPDATED LINE:
from langchain_huggingface import HuggingFaceEmbeddings

# Modern chain paths via langchain_classic
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Load configuration parameters
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

CHUNK_SIZE = config["rag"]["chunk_size"]
CHUNK_OVERLAP = config["rag"]["chunk_overlap"]
RETRIEVAL_K = config["rag"]["retrieval_k"]
MODEL_NAME = config["rag"]["model_name"]

def run_rag_pipeline(query: str, sample_text_path: str):
    """
    Initializes a dynamic RAG pipeline based on config settings 
    and answers an incoming query using Groq and HuggingFace.
    """
    if not os.environ.get("GROQ_API_KEY"):
        raise ValueError("Please set your GROQ_API_KEY environment variable.")

    # 2. Ingestion: Load a sample document
    loader = TextLoader(sample_text_path)
    docs = loader.load()

    # 3. Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(docs)

    # 4. Storage & Retrieval: Completely free local embeddings
    print("-> Loading local embeddings model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})

    # 5. Generation: Routing through Groq
    llm = ChatGroq(model=MODEL_NAME, temperature=0)
    
    system_prompt = (
        "You are an expert assistant. Use the following pieces of retrieved context "
        "to answer the question. If you don't know the answer, say that you don't know.\n\n"
        "Context:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 6. Assemble the Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # 7. Execute the Pipeline
    response = rag_chain.invoke({"input": query})
    
    return {
        "answer": response["answer"],
        "retrieved_contexts": [doc.page_content for doc in response["context"]]
    }

if __name__ == "__main__":
    # Create a quick dummy sample file to test the setup
    sample_file = "sample.txt"
    with open(sample_file, "w") as f:
        f.write(
            "The Mars Rover Mission was launched in 2020 to seek signs of ancient life. "
            "It successfully landed in the Jezero Crater in February 2021. The rover, "
            "named Perseverance, has been collecting rock core samples ever since."
        )

    # Run a test query
    test_query = "Where did the Mars Rover land?"
    print(f"--- Running Query: '{test_query}' ---")
    result = run_rag_pipeline(test_query, sample_file)
    
    print("\n[Generated Answer]:")
    print(result["answer"])
    print("\n[Retrieved Contexts]:")
    for i, context in enumerate(result["retrieved_contexts"], 1):
        print(f"Chunk {i}:\n{context}\n")

    # Clean up dummy file
    if os.path.exists(sample_file):
        os.remove(sample_file)