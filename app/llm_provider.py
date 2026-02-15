import os
from groq import Groq

# -----------------------
# Configuration
# -----------------------

GROQ_MODEL_GENERATOR = "llama-3.1-8b-instant"
GROQ_MODEL_EVALUATOR = "llama3-70b-8192"

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables.")
        _client = Groq(api_key=api_key)
    return _client


# -----------------------
# Generator (Main LLM)
# -----------------------

def call_generator(prompt: str, temperature: float = 0.7) -> str:
    try:
        client = _get_client()

        response = client.chat.completions.create(
            model=GROQ_MODEL_GENERATOR,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=800,
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"Groq generator failed: {e}"


# -----------------------
# Evaluator (Low Temp)
# -----------------------

def call_evaluator(prompt: str) -> str:
    try:
        client = _get_client()

        response = client.chat.completions.create(
            model=GROQ_MODEL_EVALUATOR,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,   # deterministic
            max_tokens=300,
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"Groq evaluator failed: {e}"





# from langchain_community.llms import Ollama

# _generator = None
# _evaluator = None

# def _get_generator():
#     global _generator
#     if _generator is None:
#         _generator = Ollama(
#             # model="llama3.1:8b",
#             model="llama2",
#             temperature=0.7,
#         )
#     return _generator

# def _get_evaluator():
#     global _evaluator
#     if _evaluator is None:
#         _evaluator = Ollama(
#             model="phi3",  # faster smaller model
#             # model="llama2-7b",  
#             temperature=0.0,
#         )
#     return _evaluator


# def call_generator(prompt: str) -> str:
#     return _get_generator().invoke(prompt)


# def call_evaluator(prompt: str) -> str:
#     return _get_evaluator().invoke(prompt)









# import requests
# import json

# # ---------------- Config ----------------
# GENERATOR_MODEL = "llama2"           # Best generator model locally
# EVALUATOR_MODEL = "llama2-7b"       # Smaller evaluator model for speed
# # OLLAMA_API_URL = "http://localhost:11434"

# # ---------------- Generator ----------------
# def call_generator(prompt: str) -> str:
#     payload = {
#         "model": GENERATOR_MODEL,
#         "prompt": prompt,
#         "max_tokens": 512,
#         "temperature": 0.7
#     }
#     resp = requests.post(f"{OLLAMA_API_URL}/generate", json=payload)
#     if resp.status_code == 200:
#         data = resp.json()
#         # Ollama returns 'completion' text
#         return data.get("completion", "")
#     else:
#         raise RuntimeError(f"Generator error: {resp.text}")


# # ---------------- Evaluator ----------------
# def call_evaluator(prompt: str) -> str:
#     payload = {
#         "model": EVALUATOR_MODEL,
#         "prompt": prompt,
#         "max_tokens": 256,
#         "temperature": 0.0  # deterministic evaluation
#     }
#     resp = requests.post(f"{OLLAMA_API_URL}/generate", json=payload)
#     if resp.status_code == 200:
#         data = resp.json()
#         return data.get("completion", "")
#     else:
#         raise RuntimeError(f"Evaluator error: {resp.text}")




# # # app/llm_provider.py

# # import os
# # from dotenv import load_dotenv
# # from langchain_community.llms import huggingface_hub
# # from app.config import *

# # load_dotenv()

# # # ---------------------------
# # # Generator Model
# # # ---------------------------

# # generator_llm = huggingface_hub(
# #     repo_id=GENERATOR_MODEL,
# #     huggingfacehub_api_token=HF_TOKEN,
# #     temperature=TEMPERATURE_GEN,
# #     max_new_tokens=MAX_TOKENS,
# # )

# # # ---------------------------
# # # Evaluator Model
# # # ---------------------------

# # evaluator_llm = huggingface_hub(
# #     repo_id=EVALUATOR_MODEL,
# #     huggingfacehub_api_token=HF_TOKEN,
# #     temperature=TEMPERATURE_EVAL,
# #     max_new_tokens=MAX_TOKENS,
# # )


# # # ---------------------------
# # # Call Functions
# # # ---------------------------

# # def call_generator(prompt: str) -> str:
# #     try:
# #         return generator_llm.invoke(prompt)
# #     except Exception as e:
# #         return f"Generator LLM error: {e}"


# # def call_evaluator(prompt: str) -> str:
# #     try:
# #         return evaluator_llm.invoke(prompt)
# #     except Exception as e:
# #         return f"Evaluator LLM error: {e}"










# # # from langchain_community.llms import huggingface_hub
# # # from app.config import *

# # # # Generator Model
# # # generator_llm = huggingface_hub(
# # #     repo_id=GENERATOR_MODEL,
# # #     huggingfacehub_api_token=HF_TOKEN,
# # #     model_kwargs={
# # #         "temperature": TEMPERATURE_GEN,
# # #         "max_new_tokens": MAX_TOKENS,
# # #     },
# # # )

# # # # Evaluator Model (low temperature for strict evaluation)
# # # evaluator_llm = huggingface_hub(
# # #     repo_id=EVALUATOR_MODEL,
# # #     huggingfacehub_api_token=HF_TOKEN,
# # #     model_kwargs={
# # #         "temperature": TEMPERATURE_EVAL,
# # #         "max_new_tokens": MAX_TOKENS,
# # #     },
# # # )











# # # # from langchain_community.llms import HuggingFaceEndpoint
# # # # from config import *

# # # # summarizer_llm = HuggingFaceEndpoint(
# # # #     endpoint_url=SUM_ENDPOINT,
# # # #     task="text-generation",
# # # #     temperature=0.3,
# # # #     max_new_tokens=512,
# # # # )

# # # # qa_llm = HuggingFaceEndpoint(
# # # #     endpoint_url=QA_ENDPOINT,
# # # #     task="text-generation",
# # # #     temperature=0.6,
# # # #     max_new_tokens=1024,
# # # # )

# # # # code_llm = HuggingFaceEndpoint(
# # # #     endpoint_url=CODE_ENDPOINT,
# # # #     task="text-generation",
# # # #     temperature=0.4,
# # # #     max_new_tokens=1024,
# # # # )

# # # # analysis_llm = HuggingFaceEndpoint(
# # # #     endpoint_url=ANALYSIS_ENDPOINT,
# # # #     task="text-generation",
# # # #     temperature=0.7,
# # # #     max_new_tokens=1024,
# # # # )

# # # # evaluator_llm = HuggingFaceEndpoint(
# # # #     endpoint_url=EVAL_ENDPOINT,
# # # #     task="text-generation",
# # # #     temperature=0.0,
# # # #     max_new_tokens=512,
# # # # )




# # # # # app/llm_provider.py
# # # # from langchain_community.llms import Ollama

# # # # _llm = None


# # # # def _get_llm():
# # # #     """Lazy-load Ollama LLM (local, no API key)."""
# # # #     global _llm
# # # #     if _llm is None:
# # # #         _llm = Ollama(
# # # #             model="llama3.1:8b",
# # # #             temperature=0.2,
# # # #         )
# # # #     return _llm


# # # # def call_llm(prompt: str) -> str:
# # # #     try:
# # # #         llm = _get_llm()
# # # #         return llm.invoke(prompt)
# # # #     except Exception as e:
# # # #         return f"LLM call failed: {e}"