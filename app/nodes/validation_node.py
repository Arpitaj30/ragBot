import numpy as np
import json
import re
from app.graph_state import RAGState
from app.llm_provider import call_evaluator
from app.rag_pipeline import get_embeddings  # you must have this
from sklearn.metrics.pairwise import cosine_similarity


def cosine(a, b):
    return float(cosine_similarity([a], [b])[0][0])


def validation_node(state: RAGState):

    question = state["question"]
    answer = state["answer"]
    contexts = state["contexts"]

    context_text = "\n".join(contexts)

    # ✅ Get embedding model first
    embeddings = get_embeddings()

    # ✅ Now embed properly
    q_emb = embeddings.embed_query(question)
    a_emb = embeddings.embed_query(answer)
    c_emb = embeddings.embed_query(context_text)

    # ---- METRICS ---- #
    relevance = cosine(q_emb, a_emb)
    coverage = cosine(a_emb, c_emb)

    length_ratio = min(len(answer) / max(len(context_text), 1), 1.0)
    completeness = coverage * length_ratio

    clarity = min(len(answer) / 500, 1.0)

    quality_score = np.mean([
        relevance,
        coverage,
        completeness,
        clarity
    ])

    threshold = 0.55 + (0.1 * (1 - coverage))

    validated = quality_score >= threshold

    result = {
        "valid": bool(validated),
        "coverage": float(coverage),
        "completeness": float(completeness),
        "relevance": float(relevance),
        "clarity": float(clarity),
        "reason": "Mathematical validation"
    }

    return {
        "evaluations": [result],
        "validated": validated,
        "evaluated": True,
        "quality_score": float(quality_score),
        "reasoning_trace": [{
            "step": "validation",
            "quality_score": float(quality_score),
            "threshold": float(threshold),
            "validated": bool(validated)
        }]
    }




# def validation_node(state: RAGState):

#     question = state["question"]
#     answer = state["answer"]
#     contexts = state["contexts"]

#     context_text = "\n".join(contexts)

#     # Generate embeddings
#     q_emb = get_embeddings(question)
#     a_emb = get_embeddings(answer)
#     c_emb = get_embeddings(context_text)

#     # ---- METRICS ---- #

#     relevance = cosine(q_emb, a_emb)

#     coverage = cosine(a_emb, c_emb)

#     length_ratio = min(len(answer) / max(len(context_text), 1), 1.0)
#     completeness = coverage * length_ratio

#     clarity = min(len(answer) / 500, 1.0)

#     # Final score
#     quality_score = np.mean([
#         relevance,
#         coverage,
#         completeness,
#         clarity
#     ])

#     # Dynamic threshold
#     threshold = 0.55 + (0.1 * (1 - coverage))

#     validated = quality_score >= threshold

#     result = {
#         "valid": bool(validated),
#         "coverage": float(coverage),
#         "completeness": float(completeness),
#         "relevance": float(relevance),
#         "clarity": float(clarity),
#         "reason": "Mathematical validation"
#     }

#     return {
#         "evaluations": [result],
#         "validated": validated,
#         "quality_score": float(quality_score)
#     }











# import json
# from app.graph_state import RAGState
# from app.llm_provider import call_evaluator
# # from app.rag_pipeline import detect_hallucination, validate_answer

# # def validation_node(state):
# #     answer = state["answer"]
# #     question = state["question"]
# #     contexts = state["contexts"]

# #     eval_result = validate_answer(question, answer, contexts)
# #     halluc_report = detect_hallucination(answer, contexts)
# #     validated = eval_result.get("valid", False) and not halluc_report.get("hallucinated", False)

# #     return {
# #         "evaluations": [eval_result],
# #         "hallucinations": [halluc_report],
# #         "validated": validated
# #     }

# def validation_node(state: RAGState):

#     prompt = f"""
#     You are a strict answer assessor.

#     Question:
#     {state['question']}

#     Answer:
#     {state['answer']}

#     Context:
#     {chr(10).join(state['contexts'])}

#     Evaluate the answer and return JSON ONLY:

#     {{
#         "valid": true/false,
#         "coverage": 0-1,
#         "completeness": 0-1,
#         "relevance": 0-1,
#         "clarity": 0-1,
#         "reason": "short explanation"
#     }}
#     """

#     raw = call_evaluator(prompt)

#     try:
#         result = json.loads(raw)
#     except:
#         result = {
#             "valid": False,
#             "coverage": 0.0,
#             "completeness": 0.0,
#             "relevance": 0.0,
#             "clarity": 0.0,
#             "reason": "Invalid JSON"
#         }

#     quality_score = (
#         result["coverage"] +
#         result["completeness"] +
#         result["relevance"] +
#         result["clarity"]
#     ) / 4

#     return {
#         "evaluations": [result],
#         "validated": result["valid"],
#         "quality_score": float(quality_score)
#     }









    # prompt = f"""
    # You are a strict answer quality evaluator.

    # Question: {state['question']}
    # Answer: {state['answer']}
    # Context: {chr(10).join(state['contexts'])}

    # Score 0-1 for:
    # - coverage (does it cover full question?)
    # - completeness (missing info?)
    # - relevance (on-topic?)
    # - clarity (well explained?)

    # Return JSON only:
    # {{
    #     "coverage": 0-1,
    #     "completeness": 0-1,
    #     "relevance": 0-1,
    #     "clarity": 0-1
    # }}
    # """

    # raw = call_evaluator(prompt)

    # try:
    #     result = json.loads(raw)
    # except:
    #     result = {
    #         "coverage": 0.0,
    #         "completeness": 0.0,
    #         "relevance": 0.0,
    #         "clarity": 0.0
    #     }

    # quality_score = sum(result.values()) / len(result)

    # return {
    #     "evaluations": [result],
    #     "quality_score": float(quality_score)
    # }