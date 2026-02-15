# from typing import TypedDict, List, Dict
# from typing_extensions import Annotated
# from operator import add

# class RAGState(TypedDict):
#     question: str
#     namespace: str

    
#     raw_texts: Annotated[List[str], add]
#     contexts: Annotated[List[str], add]      #append updates instead of replacing

#     answer: str
#     # answer: Annotated[List[str], add]
#     evaluations: Annotated[List[Dict], add]
#     hallucinations: Annotated[List[Dict], add]

#     # evaluation: Dict
#     # hallucination: Dict

#     # reasoning_trace: List[Dict]  # internal chain storage

#     reasoning_trace: Annotated[List[Dict], add]

#     # loop control
#     validated: bool
#     evaluated: bool
#     hallucinated: bool




from typing import TypedDict, List, Dict
from typing_extensions import Annotated
from operator import add

class RAGState(TypedDict):
    question: str
    namespace: str

    raw_texts: Annotated[List[str], add]
    contexts: Annotated[List[str], add]

    answer: str
    evaluations: Annotated[List[Dict], add]
    hallucinations: Annotated[List[Dict], add]
    reasoning_trace: Annotated[List[Dict], add]

    # Loop control
    validated: bool
    evaluated: bool
    hallucinated: bool

    quality_score: float
    final_confidence: float

    retry_count: int