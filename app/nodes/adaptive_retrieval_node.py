from app.graph_state import RAGState
from app.rag_pipeline import retrieve_context
import app.config as config
from app.config import CONFIDENCE_THRESHOLD, TOP_K

def retrieve_context_node(state):
    # def retrieve_context_node(state: RAGState):
    print("\n====== RETRIEVE NODE ======")

    # 🔥 Increment retry ONLY if this is not first attempt
    retry_count = state.get("retry_count", 0)

    if state.get("final_confidence", 1.0) < CONFIDENCE_THRESHOLD:
        retry_count += 1

    print("Retry Count:", retry_count)
    retry_count = state.get("retry_count", 0)

    # If this is NOT first execution, then this is a retry
    # if "final_confidence" in state:
    #     retry_count += 1

    question = state["question"].lower()
    effective_top_k = TOP_K

    if any(w in question for w in ["summary", "summarize", "overview"]):
        effective_top_k = max(TOP_K, 12)

    if any(w in question for w in ["compare", "difference", "analysis"]):
        effective_top_k = max(TOP_K, 10)

    contexts, raw_texts = retrieve_context(
        state["question"],
        state["namespace"],
        top_k=effective_top_k
    )

    return {
        "contexts": contexts,
        "raw_texts": raw_texts,
        "retry_count": retry_count,
        "retrieval_done": True,
        "reasoning_trace": state.get("reasoning_trace", []) + [{
            "step": "adaptive_retrieval",
            "top_k_used": effective_top_k,
            "chunks": len(contexts),
            "retry_count": retry_count
        }]
    }
