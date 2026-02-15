from app.llm_provider import call_generator

def reasoning_node(state):
    """
    Internal reasoning step.
    Produces structured reasoning that is NOT shown to the user.
    """

    question = state["question"]
    contexts = state["contexts"]

    prompt = f"""
        You are an internal reasoning engine.
        Think step-by-step internally.
        DO NOT produce final answer.
        Explain what information is relevant.

        Analyze the question and context step by step.
        Do NOT answer the question.
        Instead:
        1. Identify what the question is asking.
        2. Identify key facts from the context.
        3. Plan how to answer strictly from context.

        Return reasoning only.
        Do NOT provide final answer.
            
        Question:
        {question}

        Context:
        {chr(10).join(contexts)}
    """
    
    reasoning = call_generator(prompt)
    return {
        "reasoning_trace": 
        [{
            "step": "reasoning", 
            "analysis": reasoning
        }]
    }