from app.services.free_embedder import embed_texts
from app.services.free_google_llm import free_google_llm
from app.services.vectordb import faiss_index
import numpy as np
import logging

logger = logging.getLogger(__name__)

# Enhanced legal prompt for better explanations
LEGAL_SIMPLIFICATION_PROMPT = """You are NyayaAI, an AI assistant that helps people understand legal documents in simple, clear language.

TASK: Analyze the user's document clause and provide a plain-language explanation, highlighting any risks or important points.

USER'S DOCUMENT CLAUSE:
{user_clause}

RELEVANT LEGAL REFERENCES:
{kb_info}

USER QUESTION: {query}

Please provide a clear explanation using this format:

**What this means in simple English:**
[Explain the clause in everyday language that anyone can understand]

**Potential risks or concerns:**
[Point out any unfavorable terms, hidden costs, or things to watch out for]

**How this compares to typical contracts:**
[Compare with standard practices based on the reference materials]

**What you should consider doing:**
[Practical next steps or actions the user might take]

**Important reminder:** This explanation is for informational purposes to help you understand your document. It's not legal advice. For legal guidance, consult with a qualified attorney.

Please keep your explanation helpful, clear, and easy to understand:"""

def generate_legal_answer(query: str, user_clause: dict, kb_hits: list) -> str:
    """Generate legal explanation using free Gemini model"""
    if free_google_llm is None:
        return "Error: Google AI not initialized. Please check your API key configuration."
    
    # Format knowledge base information
    kb_info = ""
    if kb_hits:
        for i, hit in enumerate(kb_hits, 1):
            source_info = f"Reference {i} ({hit.get('act', 'Legal Document')})"
            text_preview = hit.get('text', '')[:350]  # Limit length for context
            kb_info += f"{source_info}:\n{text_preview}...\n\n"
    else:
        kb_info = "No specific legal references found in knowledge base."
    
    # Create the prompt
    prompt = LEGAL_SIMPLIFICATION_PROMPT.format(
        query=query,
        user_clause=user_clause.get('text', ''),
        kb_info=kb_info
    )
    
    # Generate response using free Gemini
    return free_google_llm.generate_legal_explanation(prompt)

def retrieve_top_k_for_text(text: str, k=3):
    """Retrieve top-k similar documents from knowledge base"""
    if not text.strip():
        return []
    
    try:
        vec = embed_texts([text])
        results = faiss_index.search(vec, top_k=k)
        return results
    except Exception as e:
        logger.error(f"Error in retrieval: {e}")
        return []

def build_and_run_rag(user_doc_clauses, query_text, k=3):
    """Enhanced RAG pipeline with free Google AI"""
    if not user_doc_clauses:
        return {"error": "No document clauses provided"}
    
    try:
        # Find most relevant user clause
        clause_texts = [c.get('text', '') for c in user_doc_clauses if c.get('text')]
        if not clause_texts:
            return {"error": "No valid text found in document clauses"}
        
        clause_embs = embed_texts(clause_texts)
        q_emb = embed_texts([query_text])
        
        # Find best matching clause
        sims = (clause_embs @ q_emb.T).squeeze()
        if sims.ndim == 0:  # Single clause case
            best_idx = 0
        else:
            best_idx = int(np.argmax(sims))
        
        best_user_clause = user_doc_clauses[best_idx]
        
        # Retrieve from knowledge base
        kb_results = retrieve_top_k_for_text(query_text, k=k)
        
        # Generate AI-powered answer using FREE Gemini
        ai_answer = generate_legal_answer(query_text, best_user_clause, kb_results)
        
        return {
            "answer": ai_answer,
            "user_clause": best_user_clause,
            "kb_hits": kb_results,
            "sources": [f"{r.get('act', 'Legal Reference')} - {r.get('section', '')}" for r in kb_results],
            "model_used": "gemini-1.5-flash (free)"
        }
        
    except Exception as e:
        logger.error(f"Error in RAG pipeline: {e}")
        return {"error": f"Error processing request: {str(e)}"}