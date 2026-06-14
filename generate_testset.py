import os
import json
import pandas as pd
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

def build_evaluation_dataset():
    print("--- Starting Clean Evaluation Dataset Generation via Groq ---")
    
    if not os.environ.get("GROQ_API_KEY"):
        raise ValueError("Please set your GROQ_API_KEY environment variable to execute generation.")

    # 1. Ingest source documents from our directory
    print("-> Loading source files from ./documents...")
    loader = DirectoryLoader("./documents", glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()
    
    if not documents:
        print("Error: No documents found in your './documents' folder!")
        return

    # Combine file contexts into a readable reference block
    combined_content = "\n\n".join([doc.page_content for doc in documents])

    # 2. Setup our ultra-fast Groq LLM

    # Updated to Groq's active 70B parameter model
    print("-> Initializing Groq LLM (Llama-3.3-70b)...")
    groq_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)

    # 3. Create an explicit schema instruction prompt
    system_prompt = (
        "You are an expert QA engineer. Your task is to look at the provided source text "
        "and generate exactly 3 unique evaluation rows for a RAG testing suite.\n\n"
        "Each row MUST contain a 'question' based on the text, and a detailed 'ground_truth' "
        "answer derived strictly from the text.\n\n"
        "You MUST return your response ONLY as a valid JSON list containing exactly 3 objects. "
        "Do not include markdown blocks like ```json or trailing prose.\n"
        "Format matches exactly:\n"
        "[\n"
        "  {{\"question\": \"Question text here\", \"ground_truth\": \"Answer text here\"}},\n"
        "  ...\n"
        "]"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Source Text:\n{text}")
    ])

    # 4. Chain components together and execute
    print("-> Asking Llama-3.1-70b to synthesize testing questions...")
    chain = prompt | groq_llm | JsonOutputParser()
    
    try:
        raw_output = chain.invoke({"text": combined_content})
        
        # 5. Convert JSON records directly into a DataFrame
        df = pd.DataFrame(raw_output)
        
        # Rename or structure columns to align with evaluation requirements
        output_filename = "eval_dataset.csv"
        df.to_csv(output_filename, index=False)
        
        print(f"\n🎉 Success! Evaluation dataset compiled and saved to '{output_filename}'")
        print("\n--- Generated Preview ---")
        print(df.to_string())
        
    except Exception as e:
        print(f"\nAn error occurred during parsing: {e}")
        print("Please check your Groq API connectivity or model limits.")

if __name__ == "__main__":
    build_evaluation_dataset()