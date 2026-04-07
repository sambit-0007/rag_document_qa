"""
Step 7: RAGAS Evaluation Harness
RAGAS: RAG Assessment- Open Source Eval Framework

Metrics Tracked:
    - Faithfulness: Is the answer grounded in retrieved context?
    - answer_relevancy: Does the answer actually address the question?
    - context_recall: Did we retrieve all relevant information?

Golden Dataset: 20 Hand-crafted Q7A pairs covering:

    - Easy: Answer fully in one chunk
    - Medium: Needs two chunks / cross-references
    - Hard: Requires inference across multiple sections

Usage:
    python evaluation/ragas_eval.py --eval_file evaluation/golden_qa.json

NOTE: RAGAS needs an LLM for Evaluation. We use GROQ.
      It evaluates the RAG pipeline, not the answer's factual correctness.
"""

import os
import json
import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from groq import Groq

from backend.ingestion.vector_store import VectorStore
from backend.retrieval.retriever import Retriever

load_dotenv()
# Sample Golden Q&A Dataset
SAMPLE_GOLDEN_QA = [
    # ----- EASY: Answer in one chunk -----
    {
        "question": "What is the Bhagavad Gita and where does it originate from?",
        "ground_truth": "The Bhagavad Gita is a spiritual guidebook presented as a conversation between Lord Krishna and Arjuna, and it is part of the Indian epic Mahabharata.",
        "difficulty": "easy"
    },
    {
        "question": "Why did Arjuna hesitate to fight in the war?",
        "ground_truth": "Arjuna was overcome with grief and emotional conflict because he saw his relatives, teachers, and friends on both sides of the battlefield and did not want to kill them.",
        "difficulty": "easy"
    },

    # ----- MEDIUM: Needs 2+ chunks -----
    {
        "question": "What is the main teaching Krishna gives to Arjuna regarding duty?",
        "ground_truth": "Krishna teaches Arjuna to perform his prescribed duty without attachment to the outcome and not avoid responsibilities due to emotions or fear.",
        "difficulty": "medium"
    },
    {
        "question": "How is the Bhagavad Gita structured in terms of chapters and themes?",
        "ground_truth": "The Bhagavad Gita has 18 chapters divided into three sections: the first focuses on acquiring spiritual knowledge, the second on devotion and divine knowledge, and the third elaborates on these concepts.",
        "difficulty": "medium"
    },

    # ----- HARD: Requires inference -----
    {
        "question": "What is the symbolic meaning of the battlefield in the Bhagavad Gita?",
        "ground_truth": "The battlefield symbolizes the human mind and body, where the struggle between good and evil thoughts takes place.",
        "difficulty": "hard"
    },
    {
        "question": "Why is the Bhagavad Gita considered relevant to all human beings?",
        "ground_truth": "It addresses universal human struggles such as doubt, fear, duty, and moral conflict, using Arjuna’s situation as an example applicable to everyone.",
        "difficulty": "hard"
    },

    # ----- OUT OF SCOPE: Should trigger refusal -----
    {
        "question": "What are the economic policies of modern India?",
        "ground_truth": "REFUSAL_EXPECTED",
        "difficulty": "out_of_scope"
    }
]

class RAGEvaluator:
    """
    Evaluates the RAG pipeline using LLM-as-judge approach.
    Since RAGAS library requires specific setup with Langchain, 
    we implement the core metrics manually using Groq as the judge LLM.
    This is equivalent to what RAGAS does under the hood.
    """

    def __init__(self, retriever: Retriever, groq_client: Groq):
        self.retriever = retriever
        self.groq_client=groq_client
        self.model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    def generate_answer(self, question:str, context:str)-> str:

        """Generate an answer using RAG pipeline"""
        system_prompt=f"""You are a precise document Q&A assistant.
        Answer ONLy from the provided context. For every factual claim, cite[Source: filename, Page N].
        If the context does not contain enough information, say: " I cannot find a reliable answer in the provided documents."

        CONTEXT: 
        {context}"""

        response = self.groq_client.chat.completions.create(
            model=self.model,
            message=[
                {"role":"system", "content":system_prompt},
                {"role": "user", "content":question}
            ], 
            temperature=0.1,
            max_tokens=512,
        )
        return response.choices[0].message.content
    
    def score_faithfulness(self, answer:str, context:str)-> float:

        """
        Faithfulness: Is every claim in the answer supported by the context?
        Score: 0(Hallucinated) to 1 (Fully Grounded)
        Method: LLM-as-judge checks each sentence against the context
        """

        prompt = f"""You are evaluating whether an AI answer is faithful to its source context.
        CONTEXT:
        {context[:2000]}

        ANSWER:
        {answer}

        Score the answer's faithfulness from 0.0 to 1.0:
        - 1.0: Every claim in the answer is directly supported by the context
        - 0.7: Most claims are supported, minor extrapolations
        - 0.5: Some claims are unsupported or inferred
        - 0.0: Answer contains hallucinations not in the context

        Respond with ONLY a decimal number between 0.0 and 1.0. Nothing else"""

        response= self.groq_client.chat.completions.create(
            model=self.model,
            messages=[{"role":"user", "content": prompt}],
            temperature=0.1,
            max_tokens=10
        )

        try:
            score = float(response.choices[0].message.content.strip())
            return max(0.0, min (1.0, score))
        except ValueError:
            return 0.5
        

    def score_answer_relevancy(self, question:str, answer:str) -> float:
        """
        Answer Relevancy: Does the answer actually address the question?
        Score: 0 (off-topic) to 1 (directly answers the question)
        """

        prompt = f"""Score how well this answer addresses the question.
QUESTION: {question}

ANSWER:{answer}

Score from 0.0 to 1.0:

- 1.0: Answer directly and completely addresses the question
- 0.7: Answer mostly addresses the question with minor gaps
- 0.5: Answer partially addresses the question
- 0.0: Answer is completely off-topic or refuses without good reason
Note: A proper refusal for out-of-scope questions should score 0.8+

Respond with ONLY a decimal number between 0.0 to 1.0. Nothing else."""
        

        response = self.groq_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content":prompt}],
            temperature=0.1,
            max_tokens=10,
        )

        try:
            score = float(response.choices[0].message.content.strip())
            return max(0.0, min(1.0, score))
        except ValueError:
            return 0.5
        

    def score_context_recall(self, question: str, ground_truth: str, context: str) -> float:
        """
        Context Recall: Did we retrieve all the information needed to answer?
        Score: 0 (missing all needed info) to 1 (all info present in context)
        """
        if ground_truth == "REFUSAL_EXPECTED":
            # For out-of-scope questions, recall is irrelevant
            return 1.0
        
        prompt = f"""Given this question and its expected answer, does the retrieved context contain 
all the information needed to produce the correct answer?

QUESTION: {question}

EXPECTED ANSWER: {ground_truth}

RETRIEVED CONTEXT:
{context[:2000]}

Score from 0.0 to 1.0:
- 1.0: Context contains all information needed for the expected answer
- 0.7: Context contains most but not all needed information  
- 0.5: Context contains partial information
- 0.0: Context is completely missing the needed information

Respond with ONLY a decimal number between 0.0 and 1.0. Nothing else."""
        
        response = self.groq_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10,
        )
        
        try:
            score = float(response.choices[0].message.content.strip())
            return max(0.0, min(1.0, score))
        except ValueError:
            return 0.5
        
    def evaluate_dataset(self, qa_pairs:List[Dict[str, Any]],
                        output_file: str = "evaluation/results.json"
    ) -> Dict[str, Any]:
        """
        Run full evaluation on a golden Q&A dataset.
        
        Returns aggregate scores and per-question results.
        """
        print(f"\n{'='*60}")
        print(f"RAGAS Evaluation — {len(qa_pairs)} questions")
        print(f"{'='*60}\n")
        
        results = []
        
        for i, qa in enumerate(qa_pairs, 1):
            question = qa["question"]
            ground_truth = qa["ground_truth"]
            difficulty = qa.get("difficulty", "unknown")
            
            print(f"[{i}/{len(qa_pairs)}] ({difficulty}) {question[:60]}...")
            
            # Retrieve context
            retrieval = self.retriever.retrieve(question)
            context = retrieval["context"]
            
            # Generate answer
            answer = self.generate_answer(question, context)
            
            # Score on 3 metrics
            faithfulness = self.score_faithfulness(answer, context)
            relevancy = self.score_answer_relevancy(question, answer)
            recall = self.score_context_recall(question, ground_truth, context)
            
            result = {
                "question": question,
                "ground_truth": ground_truth,
                "answer": answer,
                "difficulty": difficulty,
                "sources_retrieved": len(retrieval["sources"]),
                "metrics": {
                    "faithfulness": faithfulness,
                    "answer_relevancy": relevancy,
                    "context_recall": recall,
                    "average": (faithfulness + relevancy + recall) / 3,
                }
            }
            
            results.append(result)
            
            # Print per-question scores
            print(f"   Faithfulness    : {faithfulness:.2f} {'✅' if faithfulness >= 0.75 else '⚠️'}")
            print(f"   Answer Relevancy: {relevancy:.2f} {'✅' if relevancy >= 0.75 else '⚠️'}")
            print(f"   Context Recall  : {recall:.2f} {'✅' if recall >= 0.70 else '⚠️'}")
            print()
        
        # Aggregate scores
        avg_faithfulness = sum(r["metrics"]["faithfulness"] for r in results) / len(results)
        avg_relevancy = sum(r["metrics"]["answer_relevancy"] for r in results) / len(results)
        avg_recall = sum(r["metrics"]["context_recall"] for r in results) / len(results)
        
        summary = {
            "timestamp": datetime.now().isoformat(),
            "total_questions": len(qa_pairs),
            "aggregate_metrics": {
                "faithfulness": round(avg_faithfulness, 3),
                "answer_relevancy": round(avg_relevancy, 3),
                "context_recall": round(avg_recall, 3),
            },
            "targets": {
                "faithfulness": 0.75,
                "answer_relevancy": 0.75,
                "context_recall": 0.70,
            },
            "results": results,
        }
        
        # Save to JSON
        Path(output_file).parent.mkdir(exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(summary, f, indent=2)
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"📊 EVALUATION SUMMARY")
        print(f"{'='*60}")
        print(f"Faithfulness     : {avg_faithfulness:.3f} {'✅ PASS' if avg_faithfulness >= 0.75 else '❌ FAIL (target: 0.75)'}")
        print(f"Answer Relevancy : {avg_relevancy:.3f} {'✅ PASS' if avg_relevancy >= 0.75 else '❌ FAIL (target: 0.75)'}")
        print(f"Context Recall   : {avg_recall:.3f} {'✅ PASS' if avg_recall >= 0.70 else '❌ FAIL (target: 0.70)'}")
        print(f"{'='*60}")
        print(f"\n💡 Interpretation:")
        if avg_faithfulness < 0.75:
            print("   Low faithfulness → Tighten the system prompt (be more strict about grounding)")
        if avg_recall < 0.70:
            print("   Low context recall → Fix chunking (try smaller chunks) or increase top_k")
        if avg_relevancy < 0.75:
            print("   Low answer relevancy → Improve retrieval or prompt for more direct answers")
        print(f"\n📁 Detailed results saved to: {output_file}")
        
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with RAGAS metrics")
    parser.add_argument("--eval_file", type=str, default=None,
                        help="Path to JSON file with golden Q&A pairs")
    parser.add_argument("--output", type=str, default="evaluation/results.json",
                        help="Output file for results")
    args = parser.parse_args()
    
    # Load golden Q&A dataset
    if args.eval_file:
        with open(args.eval_file) as f:
            qa_pairs = json.load(f)
        print(f"📂 Loaded {len(qa_pairs)} Q&A pairs from {args.eval_file}")
    else:
        qa_pairs = SAMPLE_GOLDEN_QA
        print("📝 Using sample Q&A pairs (replace with your domain-specific questions!)")
    
    # Initialize components
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        print("❌ GROQ_API_KEY not set. Get a free key at console.groq.com")
        sys.exit(1)
    
    vector_store = VectorStore()
    retriever = Retriever(vector_store)
    groq_client = Groq(api_key=groq_key)
    
    if vector_store.collection.count() == 0:
        print("❌ No documents in vector store. Run ingestion first:")
        print("   python scripts/ingest.py --pdf_dir ./your_pdfs")
        sys.exit(1)
    
    # Run evaluation
    evaluator = RAGEvaluator(retriever, groq_client)
    summary = evaluator.evaluate_dataset(qa_pairs, args.output)