from app.graph_state import RAGState
from app.rag_pipeline import detect_hallucination, get_embeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import app.config as config


def confidence_node(state: RAGState):
    print("\n====== CONFIDENCE NODE ======")

    retry_count = state.get("retry_count", 0)
    validated = state.get("validated", False)
    quality_score = state.get("quality_score", 0.0)

    embeddings = get_embeddings()

    # ---- Compute similarity ----
    question_emb = embeddings.embed_query(state["question"])
    answer_emb = embeddings.embed_query(state["answer"])

    doc_embs = state.get("doc_embs")

    if not doc_embs:
        doc_embs = [embeddings.embed_query(t) for t in state.get("raw_texts", [])]

    if doc_embs:
        q_doc = cosine_similarity([question_emb], doc_embs)[0]
        a_doc = cosine_similarity([answer_emb], doc_embs)[0]
        similarity_score = 0.6 * np.max(q_doc) + 0.4 * np.max(a_doc)
    else:
        similarity_score = 0.0

    # ---- Hallucination ----
    halluc_report = detect_hallucination(
        state["answer"],
        state.get("raw_texts", [])
    )

    hallucinated = halluc_report.get("hallucinated", True)

    # ---- Final Confidence ----
    validation_weight = 0.2 * (0.5 + 0.5 * validated)

    final_confidence = (
        0.4 * similarity_score
        + 0.4 * quality_score
        + validation_weight
    )

    final_confidence = float(max(0.0, min(final_confidence, 1.0)))

    # ---- Track BEST answer across retries ----
    previous_best = state.get("best_confidence", 0.0)

    if final_confidence > previous_best:
        best_confidence = final_confidence
        best_answer = state["answer"]
        best_contexts = state.get("contexts")
        best_raw_texts = state.get("raw_texts")
    else:
        best_confidence = previous_best
        best_answer = state.get("best_answer")
        best_contexts = state.get("best_contexts")
        best_raw_texts = state.get("best_raw_texts")

    print("Validated:", validated)
    print("Hallucinated:", hallucinated)
    print("Similarity Score:", similarity_score)
    print("Quality Score:", quality_score)
    print("Final Confidence:", final_confidence)
    print("Best Confidence So Far:", best_confidence)
    print("Retry Count:", retry_count)
    print("Threshold:", config.CONFIDENCE_THRESHOLD)

    return {
        # Preserve doc embeddings
        "doc_embs": doc_embs,

        # Hallucination
        "hallucinations": state.get("hallucinations", []) + [halluc_report],
        "hallucinated": hallucinated,

        # Confidence
        "final_confidence": final_confidence,
        "retry_count": retry_count,

        # Best tracking
        "best_confidence": best_confidence,
        "best_answer": best_answer,
        "best_contexts": best_contexts,
        "best_raw_texts": best_raw_texts,

        # Reasoning trace
        "reasoning_trace": state.get("reasoning_trace", []) + [{
            "step": "confidence",
            "similarity": similarity_score,
            "quality_score": quality_score,
            "validated": bool(validated),
            "hallucinated": hallucinated,
            "final_confidence": final_confidence,
            "best_confidence": best_confidence,
            "retry_count": retry_count
        }]
    }







# from app.graph_state import RAGState
# from app.rag_pipeline import detect_hallucination, get_embeddings
# from sklearn.metrics.pairwise import cosine_similarity
# import numpy as np
# from app.config import CONFIDENCE_THRESHOLD

# def confidence_node(state: RAGState):
#     print("\n====== CONFIDENCE NODE ======")

#     retry_count = state.get("retry_count", 0)
#     validated = state.get("validated", False)
#     quality_score = state.get("quality_score", 0.0)

#     embeddings = get_embeddings()

#     # ---- Compute similarity ----
#     question_emb = embeddings.embed_query(state["question"])
#     answer_emb = embeddings.embed_query(state["answer"])

#     if "doc_embs" in state:
#         doc_embs = state["doc_embs"]
#     else:
#         doc_embs = [embeddings.embed_query(t) for t in state["raw_texts"]]
#         state["doc_embs"] = doc_embs

#     if doc_embs:
#         q_doc = cosine_similarity([question_emb], doc_embs)[0]
#         a_doc = cosine_similarity([answer_emb], doc_embs)[0]
#         similarity_score = 0.6 * np.max(q_doc) + 0.4 * np.max(a_doc)
#     else:
#         similarity_score = 0.0

#     # ---- Hallucination ----
#     halluc_report = detect_hallucination(
#         state["answer"],
#         state["raw_texts"]
#     )

#     hallucinated = halluc_report.get("hallucinated", True)
#     hallucination_penalty = halluc_report.get("hallucination_ratio", 1.0)

#     # ---- Final Confidence ----
#     validation_weight = 0.2 * (0.5 + 0.5 * validated)
#     final_confidence = 0.4 * similarity_score + 0.4 * quality_score + validation_weight

#     # Optional hallucination penalty
#     # final_confidence *= (1 - hallucination_penalty)

#     final_confidence = float(max(0.0, min(final_confidence, 1.0)))

#     # ---- Track BEST answer across retries ----
#     best_conf = state.get("best_confidence", 0.0)

#     if final_confidence > best_conf:
#         state["best_confidence"] = final_confidence
#         state["best_answer"] = state["answer"]
#         state["best_contexts"] = state.get("contexts")
#         state["best_raw_texts"] = state.get("raw_texts")


#     print("Validated:", validated)
#     print("Hallucinated:", hallucinated)
#     print("Similarity Score:", similarity_score)
#     print("Quality Score:", quality_score)
#     print("Final Confidence:", final_confidence)
#     print("Best Confidence So Far:", state.get("best_confidence", 0))
#     print("Retry Count:", retry_count)

#     return {
#         "hallucinations": state.get("hallucinations", []) + [halluc_report],
#         "hallucinated": hallucinated,
#         "final_confidence": final_confidence,
#         "retry_count": retry_count,
#         "reasoning_trace": state.get("reasoning_trace", []) + [{
#             "step": "confidence",
#             "similarity": similarity_score,
#             "quality_score": quality_score,
#             "validated": bool(validated),
#             "hallucinated": hallucinated,
#             "final_confidence": final_confidence,
#             "best_confidence": state.get("best_confidence", 0),
#             "retry_count": retry_count
#         }]
#     }














# # from app.graph_state import RAGState
# # from app.rag_pipeline import detect_hallucination, get_embeddings
# # from sklearn.metrics.pairwise import cosine_similarity
# # import numpy as np
# # from app.config import CONFIDENCE_THRESHOLD

# # def confidence_node(state: RAGState):
# #     print("\n====== CONFIDENCE NODE ======")

# #     retry_count = state.get("retry_count", 0)
# #     validated = state.get("validated", False)
# #     quality_score = state.get("quality_score", 0.0)

# #     embeddings = get_embeddings()

# #     # ---- Compute similarity ----
# #     question_emb = embeddings.embed_query(state["question"])
# #     answer_emb = embeddings.embed_query(state["answer"])

# #     # Use cached doc embeddings if available
# #     if "doc_embs" in state:
# #         doc_embs = state["doc_embs"]
# #     else:
# #         doc_embs = [embeddings.embed_query(t) for t in state["raw_texts"]]
# #         state["doc_embs"] = doc_embs

# #     if doc_embs:
# #         q_doc = cosine_similarity([question_emb], doc_embs)[0]
# #         a_doc = cosine_similarity([answer_emb], doc_embs)[0]
# #         similarity_score = 0.6 * np.max(q_doc) + 0.4 * np.max(a_doc)
# #     else:
# #         similarity_score = 0.0

# #     # ---- Hallucination ----
# #     halluc_report = detect_hallucination(
# #         state["answer"],
# #         state["raw_texts"]
# #     )
# #     hallucinated = halluc_report.get("hallucinated", True)
# #     hallucination_penalty = halluc_report.get("hallucination_ratio", 1.0)

# #     # ---- Final Confidence (Balanced) ----
# #     validation_weight = 0.2 * (0.5 + 0.5 * validated)  # soft validation bonus
# #     final_confidence = 0.4 * similarity_score + 0.4 * quality_score + validation_weight

# #     # Additive hallucination penalty
# #     # final_confidence -= 0.3 * hallucination_penalty
# #     # final_confidence = max(0.0, final_confidence)

# #     # Track best confidence across retries
# #     best_conf = state.get("best_confidence", 0.0)
# #     # final_confidence = max(final_confidence, best_conf)
# #     state["best_confidence"] = final_confidence

# #     best_conf = state.get("best_confidence", 0.0)

# #     if final_confidence > best_conf:
# #         state["best_confidence"] = final_confidence
# #         state["best_answer"] = state["answer"]
# #         state["best_contexts"] = state.get("contexts")
# #         state["best_raw_texts"] = state.get("raw_texts")
 
# #     # ---- Retry logic ----
# #     # Only increment if confidence is low; max retries handled by graph
# #     if final_confidence + 1e-6 < CONFIDENCE_THRESHOLD:
# #         retry_count += 1

# #     state["retry_count"] = retry_count


# #     print("Validated:", validated)
# #     print("Hallucinated:", hallucinated)
# #     print("Similarity Score:", similarity_score)
# #     print("Quality Score:", quality_score)
# #     print("Final Confidence:", final_confidence)
# #     print("Retry Count:", retry_count)

# #     return {
# #         "hallucinations": state.get("hallucinations", []) + [halluc_report],
# #         "hallucinated": hallucinated,
# #         "final_confidence": final_confidence,
# #         "retry_count": retry_count,
# #         "reasoning_trace": state.get("reasoning_trace", []) + [{
# #             "step": "confidence",
# #             "similarity": similarity_score,
# #             "quality_score": quality_score,
# #             "validated": bool(validated),
# #             "hallucinated": hallucinated,
# #             "final_confidence": final_confidence,
# #             "retry_count": retry_count
# #         }]
# #     }
