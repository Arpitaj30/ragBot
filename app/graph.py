from app.config import CONFIDENCE_THRESHOLD
from langgraph.graph import StateGraph, END
from app.graph_state import RAGState

from app.nodes.adaptive_retrieval_node import retrieve_context_node
from app.nodes.reasoning_node import reasoning_node
from app.nodes.generation_node import generation_node
from app.nodes.validation_node import validation_node
from app.nodes.confidence_node import confidence_node
from app.nodes.memory_write import memory_node
from app.nodes.finalize_node import finalize_node


workflow = StateGraph(RAGState)
workflow.set_entry_point("retrieve")

workflow.add_node("retrieve", retrieve_context_node)
workflow.add_node("reason", reasoning_node)
workflow.add_node("generate", generation_node)
workflow.add_node("validate_answer", validation_node)
workflow.add_node("confidence", confidence_node)
workflow.add_node("finalize", finalize_node)
workflow.add_node("memory", memory_node)

workflow.add_edge("retrieve", "reason")
workflow.add_edge("reason", "generate")
workflow.add_edge("generate", "validate_answer")
workflow.add_edge("validate_answer", "confidence")

MAX_RETRIES = 5

# workflow.add_conditional_edges(
#     "confidence",
#     lambda s: (
#         "retry"
#         if (
#             s.get("final_confidence", 0) + 1e-6 < CONFIDENCE_THRESHOLD
#             and s.get("retry_count", 0) < MAX_RETRIES
#         )
#         else "continue"
#     ),
#     {
#         "retry": "retrieve",
#         "continue": "finalize",
#     },
# )


workflow.add_conditional_edges(
    "confidence",
    lambda s: (
        "retry"
        if (
            (
                # not s.get("validated", False)
                # or s.get("hallucinated", False)
                # s.get("final_confidence", 0) < CONFIDENCE_THRESHOLD
                s.get("final_confidence", 0) + 1e-6 < CONFIDENCE_THRESHOLD
            )
            and s.get("retry_count", 0) < MAX_RETRIES
        )
        else "continue"
    ),
    {
        # "retry": "reason",
        "retry": "retrieve",
        "continue": "memory",
    },
)
workflow.add_edge("finalize", "memory")

workflow.add_edge("memory", END)

graph = workflow.compile()