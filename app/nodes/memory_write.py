from app.memory import add_verified_answer
import app.config as config


def memory_node(state):
    stored = False

    final_conf = state.get("final_confidence", 0.0)

    if final_conf >= config.CONFIDENCE_THRESHOLD:
        add_verified_answer(
            state["question"],
            state["answer"],
            final_conf
        )
        stored = True

    return {
        "reasoning_trace": state.get("reasoning_trace", []) + [{
            "step": "memory_write",
            "stored": stored,
            "confidence": final_conf
        }]
    }







# from app.memory import add_verified_answer
# from app.config import CONFIDENCE_THRESHOLD

# # def memory_node(state):
# #     if state.get("final_confidence", 0.0) >= CONFIDENCE_THRESHOLD and not state.get("hallucinated") and state.get("validated"):
        
# #         add_verified_answer(
# #             state["question"], 
# #             state["answer"], 
# #             state["final_confidence"]
# #         )

# #         return {"reasoning_trace": [{
# # "step": "memory_write", 
# # "stored": True, 
# # "confidence": state["final_confidence"]}]}
    
# #     return {"reasoning_trace": [{
# # "step": "memory_write", 
# # "stored": False}]}


# def memory_node(state):
#     stored = False

#     if (
#         state.get("final_confidence", 0.0) >= CONFIDENCE_THRESHOLD
#         and not state.get("hallucinated")
#         and state.get("validated")
#     ):
#         add_verified_answer(
#             state["question"],
#             state["answer"],
#             state["final_confidence"]
#         )
#         stored = True

#     return {
#         "reasoning_trace": state.get("reasoning_trace", []) + 
#         [{
#             "step": "memory_write",
#             "stored": stored,
#             "confidence": state.get("final_confidence", 0.0)
#         }]
#     }
