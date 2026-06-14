import os
import json
import re
import pandas as pd
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Import your working RAG pipeline from app.py
from app import run_rag_pipeline

def score_with_llm_judge(judge_llm, question, answer, context, ground_truth):
    """
    Acts as an LLM-as-a-Judge to grade Faithfulness, Answer Relevance,
    and Context Recall with a regex fallback to capture messy JSON structures.
    """
    system_prompt = (
        "You are an expert AI Evaluator. Your job is to grade a RAG pipeline's output.\n"
        "Analyze the input variables carefully and score them on a scale from 0.0 to 1.0.\n\n"
        "METRICS TO CALCULATE:\n"
        "1. 'faithfulness': Is the answer completely grounded in the retrieved context? If it introduces outside facts, score near 0.0.\n"
        "2. 'answer_relevance': Does the answer directly and clearly address the question?\n"
        "3. 'context_recall': Does the retrieved context contain ALL the necessary facts mentioned in the 'ground_truth'?\n\n"
        "Return your response ONLY as a raw JSON object string matching this format:\n"
        "{{\n"
        "  \"faithfulness\": 1.0,\n"
        "  \"answer_relevance\": 1.0,\n"
        "  \"context_recall\": 1.0\n"
        "}}"
    )
    
    user_prompt = (
        "User Question: {question}\n\n"
        "Ground Truth Answer: {ground_truth}\n\n"
        "Retrieved Context: {context}\n\n"
        "Generated Answer: {answer}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", user_prompt)
    ])
    
    # Run the model directly to extract raw string content for processing
    chain = prompt | judge_llm
    
    try:
        response = chain.invoke({
            "question": question,
            "answer": answer,
            "context": str(context),
            "ground_truth": ground_truth
        })
        
        raw_text = response.content
        
        # Robust Clean: Extract only the valid JSON bracket pair to strip out conversational filler
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match:
            clean_json_str = match.group(0)
            scores = json.loads(clean_json_str)
            return scores
        else:
            raise ValueError("No JSON block found in judge output.")
            
    except Exception as e:
        print(f"   ⚠️ Judge parsing warning: Bypassed format issue. Error details: {e}")
        # Soft fallback values to ensure loop execution doesn't crash
        return {"faithfulness": 0.0, "answer_relevance": 0.0, "context_recall": 0.0}

def run_system_evaluation():
    print("--- Starting Native LLM-as-a-Judge Evaluation (With Context Recall) ---")
    
    # 1. Read our gold-standard dataset sheet
    csv_file = "eval_dataset.csv"
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"Could not find '{csv_file}'. Please run 'generate_testset.py' first.")
        
    df_eval = pd.read_csv(csv_file)
    print(f"-> Loaded {len(df_eval)} test rows from {csv_file}")

    # 2. Connect to our Groq models using their flagship Llama-3.3 reasoning model
    print("-> Initializing Groq Evaluation Judges...")
    judge_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)

    results_records = []
    source_document = "./documents/company_policy.txt"

    # 3. Process Execution Loop
    print("-> Streaming live queries through the pipeline and grading outputs...")
    for idx, row in df_eval.iterrows():
        q = row["question"]
        gt = row["ground_truth"]
        print(f"   [{idx + 1}/{len(df_eval)}] Processing: '{q}'")
        
        # A. Fetch actual answers and retrieved contexts from our RAG app
        pipeline_output = run_rag_pipeline(q, source_document)
        generated_answer = pipeline_output["answer"]
        retrieved_contexts = pipeline_output["retrieved_contexts"]
        
        # B. Grade using our upgraded LLM Judge
        scores = score_with_llm_judge(judge_llm, q, generated_answer, retrieved_contexts, gt)
        
        results_records.append({
            "Question": q,
            "Ground Truth": gt,
            "Generated Answer": generated_answer,
            "Faithfulness": scores.get("faithfulness", 0.0),
            "Answer Relevance": scores.get("answer_relevance", 0.0),
            "Context Recall": scores.get("context_recall", 0.0)
        })

    # 4. Generate Final Evaluation Report
    df_results = pd.DataFrame(results_records)
    
    print("\n==============================================")
    print("🎉 SYSTEM EVALUATION REPORT COMPLETED")
    print("==============================================")
    print(df_results[["Question", "Faithfulness", "Answer Relevance", "Context Recall"]].to_string())
    
    # Print global averages to help visualize optimization gains
    print("\n💡 OVERALL METRIC AVERAGES:")
    print(f"   Avg Faithfulness:     {df_results['Faithfulness'].mean():.2f}")
    print(f"   Avg Answer Relevance: {df_results['Answer Relevance'].mean():.2f}")
    print(f"   Avg Context Recall:   {df_results['Context Recall'].mean():.2f}")

    # Save complete metrics scorecard to CSV file
    df_results.to_csv("rag_performance_scorecard.csv", index=False)
    print("\nDetailed scorecard saved to 'rag_performance_scorecard.csv'!")

if __name__ == "__main__":
    run_system_evaluation()