from app.rag_pipeline import generate_answer

def generation_node(state):
    answer = generate_answer(state["question"], state["contexts"])
    return {
        "answer": answer,
        "reasoning_trace": 
        [{
            "step": "generation", 
            "info": "Answer generated"
        }]
    }
