from app.graph_state import RAGState
import app.config as config


def finalize_node(state: RAGState):
    print("\n====== FINALIZE NODE ======")

    final_conf = state.get("final_confidence", 0.0)
    best_conf = state.get("best_confidence", 0.0)

    print("Final Confidence:", final_conf)
    print("Best Confidence:", best_conf)
    print("Threshold:", config.CONFIDENCE_THRESHOLD)

    # If current answer meets threshold
    if final_conf >= config.CONFIDENCE_THRESHOLD:
        print("Threshold met. Returning current answer.")
        return {
            "answer": state.get("answer"),
            "final_confidence": final_conf
        }

    print("Threshold NOT met. Returning BEST attempt.")

    best_answer = state.get("best_answer")

    if not best_answer:
        return {
            "answer": "I'm not confident enough in the available documents to answer this accurately.",
            "final_confidence": 0.0
        }

    return {
        "answer": best_answer,
        "contexts": state.get("best_contexts"),
        "raw_texts": state.get("best_raw_texts"),
        "final_confidence": best_conf
    }








# from app.graph_state import RAGState
# from app.config import CONFIDENCE_THRESHOLD

# def finalize_node(state: RAGState):
#     print("\n====== FINALIZE NODE ======")

#     final_conf = state.get("final_confidence", 0)
#     best_conf = state.get("best_confidence", 0)

#     # If threshold met → keep current answer
#     if final_conf >= CONFIDENCE_THRESHOLD:
#         print("Threshold met. Returning current answer.")
#         return {}

#     # Otherwise return best attempt
#     print("Threshold NOT met. Returning BEST attempt.")

#     best_answer = state.get("best_answer")
    
#     # Safety fallback
#     if not best_answer or best_conf < 0.15:
#         print("Confidence too low. Returning safe fallback.")
#         return {
#             "answer": "I'm not confident enough in the available documents to answer this accurately."
#         }

#     return {
#         "answer": best_answer,
#         "contexts": state.get("best_contexts"),
#         "raw_texts": state.get("best_raw_texts"),
#         "final_confidence": best_conf
#     }