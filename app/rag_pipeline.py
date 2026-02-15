# import re
# import uuid
# from pathlib import Path
# from typing import List, Dict, Tuple
# import numpy as np
# from sklearn.metrics.pairwise import cosine_similarity

# from langchain_community.document_loaders import (
#     PyPDFLoader, TextLoader, UnstructuredImageLoader,
#     UnstructuredPDFLoader, CSVLoader
# )
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain.schema import Document

# from app.config import EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
# from app.pinecone import get_pinecone_index
# from app.llm_provider import call_generator


# # ==========================================================
# # 🔹 LAZY EMBEDDINGS
# # ==========================================================

# _embeddings = None

# def get_embeddings():
#     global _embeddings
#     if _embeddings is None:
#         _embeddings = HuggingFaceEmbeddings(
#             model_name=EMBED_MODEL,
#             model_kwargs={"device": "cpu"},
#             encode_kwargs={"normalize_embeddings": True},
#         )
#     return _embeddings


# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=CHUNK_SIZE,
#     chunk_overlap=CHUNK_OVERLAP
# )

# # ==========================================================
# # 🔹 FILE LOAD & INGESTION
# # ==========================================================

# def load_file(path: str) -> List[Document]:
#     p = Path(path)
#     suffix = p.suffix.lower()

#     if suffix == ".pdf":
#         try:
#             return PyPDFLoader(str(p)).load()
#         except:
#             return UnstructuredPDFLoader(str(p)).load()

#     if suffix in {".txt", ".md"}:
#         return TextLoader(str(p), encoding="utf-8").load()

#     if suffix == ".csv":
#         return CSVLoader(file_path=str(p)).load()

#     if suffix in {".png", ".jpg", ".jpeg"}:
#         return UnstructuredImageLoader(str(p)).load()

#     return []


# def ingest_files(files: List[str], namespace: str) -> int:
#     docs = []
#     for f in files:
#         loaded = load_file(f)
#         print(f"[INGEST] Loaded {len(loaded)} docs from {f}")
#         docs.extend(loaded)

#     if not docs:
#         raise RuntimeError("No text extracted")

#     chunks = splitter.split_documents(docs)
#     if not chunks:
#         raise RuntimeError("No chunks created")


#     embeddings = get_embeddings()
#     index = get_pinecone_index()

#     vectors = []
#     for c in chunks:
#         vectors.append((
#             str(uuid.uuid4()),
#             embeddings.embed_query(c.page_content),
#             {
#                 "text": c.page_content,
#                 "source": c.metadata.get("source", "unknown"),
#                 "page": c.metadata.get("page", -1),
#             }
#         ))

#     print("[DEBUG] Total pages loaded:", len(docs))
#     index.upsert(vectors=vectors, namespace=namespace)
#     print(f"[INGEST] {len(vectors)} vectors stored in namespace {namespace}")
#     return len(vectors)


# # ==========================================================
# # 🔹 RETRIEVAL
# # ==========================================================

# def retrieve_context(
#     question: str,
#     namespace: str,
#     top_k: int = 5
# ) -> Tuple[List[str], List[float]]:
    
#     """
#         Retrieve relevant document chunks from Pinecone.

#         Returns:
#         - display_contexts: formatted chunks for LLM prompting
#         - raw_texts: plain text chunks for embedding similarity
#     """

#     embeddings = get_embeddings()
#     index = get_pinecone_index()
#     if index is None:
#         print("[RETRIEVE] Pinecone index not available")
#         return [], []
    
#     # 2️⃣ Namespace existence check (FIXED)
#     ns_stats = index.describe_index_stats().get("namespaces", {})
#     if namespace not in ns_stats:
#         print(f"[RETRIEVE] Namespace '{namespace}' does not exist")
#         return [], []

#     query_emb = embeddings.embed_query(question)

#     res = index.query(
#         vector=query_emb,
#         top_k=top_k,
#         include_metadata=True,
#         namespace=namespace
#     )

#     matches = res.get("matches", [])
#     if not matches:
#         print("[RETRIEVE] No matches found")
#         return [], []
    
#     # 5️⃣ Build outputs
#     display_contexts, raw_texts = [], []
#     for m in matches:
#         meta = m.get("metadata", {})
#         text = meta.get("text", "")
#         page = meta.get("page", "N/A")
#         source = meta.get("source", "unknown")
#         score = m.get("score", 0.0)

#         if not text.strip():
#             continue
#         raw_texts.append(text)
#         display_contexts.append(f"[Source: {source} | Page: {page} | Score: {score:.3f}]\n{text}")

#     print(f"[RETRIEVE] Retrieved {len(raw_texts)} chunks (top_k={top_k})")
#     return display_contexts, raw_texts


# # ==========================================================
# # 🔹 GENERATION
# # ==========================================================

# def generate_answer(question: str, contexts: List[str]) -> str:
#     prompt = f"""
# Answer strictly using the context.
# If not present, say "Not found in documents".

# Context:
# {chr(10).join(contexts)}

# Question:
# {question}
# """
#     return call_generator(prompt)


# # ==========================================================
# # 🔹 SENTENCE SPLIT
# # ==========================================================

# def split_sentences(text: str) -> List[str]:
#     sentences = re.split(r'(?<=[.!?]) +', text.strip())
#     return [s.strip() for s in sentences if s.strip()]


# # ==========================================================
# # 🔹 HALLUCINATION DETECTION (PURELY EMBEDDING)
# # ==========================================================

# def detect_hallucination(
#     answer: str,
#     raw_contexts: List[str],
#     sentence_threshold: float = 0.55,
#     ratio_threshold: float = 0.3
# ) -> Dict:

#     embeddings = get_embeddings()

#     sentences = split_sentences(answer)
#     if not sentences:
#         return {
#             "hallucinated": True,
#             "hallucination_ratio": 1.0,
#             "unsupported_sentences": [],
#             "supported_sentences": [],
#             "sentence_scores": []
#         }

#     doc_embs = [embeddings.embed_query(c) for c in raw_contexts]
#     supported = []
#     unsupported = []
#     sentence_scores = []

#     for sentence in sentences:
#         s_emb = embeddings.embed_query(sentence)
#         sims = cosine_similarity([s_emb], doc_embs)[0]
#         max_sim = float(np.max(sims))
#         sentence_scores.append((sentence, round(max_sim, 4)))

#         if max_sim >= sentence_threshold:
#             supported.append(sentence)
#         else:
#             unsupported.append(sentence)

#     hallucination_ratio = len(unsupported) / len(sentences)
#     hallucinated = hallucination_ratio > ratio_threshold

#     return {
#         "hallucinated": hallucinated,
#         "hallucination_ratio": round(hallucination_ratio, 4),
#         "unsupported_sentences": unsupported,
#         "supported_sentences": supported,
#         "sentence_scores": sentence_scores
#     }

# # ==========================================================
# # 🔹 FINAL MATHEMATICAL EVALUATION
# # ==========================================================

# def evaluate_answer(
#     question: str,
#     answer: str,
#     raw_contexts: List[str],
#     retrieval_scores: List[float],
#     threshold: float = 0.65
# ) -> Dict:

#     embeddings = get_embeddings()

#     # Precompute embeddings once
#     q_emb = embeddings.embed_query(question)
#     a_emb = embeddings.embed_query(answer)
#     doc_embs = [embeddings.embed_query(c) for c in raw_contexts]

#     q_doc = cosine_similarity([q_emb], doc_embs)[0]
#     a_doc = cosine_similarity([a_emb], doc_embs)[0]
#     q_a = cosine_similarity([q_emb], [a_emb])[0][0]

#     max_q_doc = float(np.max(q_doc))
#     max_a_doc = float(np.max(a_doc))
#     retrieval_conf = float(np.mean(retrieval_scores)) if retrieval_scores else 0.0

#     hallucination_report = detect_hallucination(answer, doc_embs)

#     penalty = hallucination_report["hallucination_ratio"]

#     final_confidence = (
#         0.4 * max_q_doc +
#         0.4 * max_a_doc +
#         0.1 * q_a +
#         0.1 * retrieval_conf
#     ) * (1 - penalty)

#     valid = final_confidence >= threshold and not hallucination_report["hallucinated"]

#     return {
#         "valid": valid,
#         "confidence": round(final_confidence, 4),
#         "metrics": {
#             "question_doc_similarity": round(max_q_doc, 4),
#             "answer_doc_similarity": round(max_a_doc, 4),
#             "question_answer_similarity": round(q_a, 4),
#             "retrieval_confidence": round(retrieval_conf, 4),
#         },
#         "hallucination_report": hallucination_report
#     }


# # ==========================================================
# # 🔹 COMPLETE PIPELINE
# # ==========================================================

# def rag_pipeline(question: str, namespace: str):

#     raw_contexts, scores = retrieve_context(question, namespace)

#     if not raw_contexts:
#         return {
#             "answer": "No relevant documents found.",
#             "evaluation": {"valid": False, "confidence": 0.0}
#         }

#     answer = generate_answer(question, raw_contexts)

#     evaluation = evaluate_answer(
#         question,
#         answer,
#         raw_contexts,
#         scores
#     )

#     return {
#         "answer": answer,
#         "evaluation": evaluation
#     }




import re
import uuid
import json
from pathlib import Path
from typing import List, Dict
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from operator import index

from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, UnstructuredImageLoader, UnstructuredPDFLoader, CSVLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

from app.config import EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
from app.memory import add_verified_answer
from app.pinecone import get_pinecone_index
from app.llm_provider import call_generator, call_evaluator


# ---------- LAZY EMBEDDINGS (CRITICAL ----------
_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, 
    chunk_overlap=CHUNK_OVERLAP
)


# ---------- FILE LOAD & INGESTION ----------
def load_file(path: str) -> List[Document]:
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".pdf":
        try:
            return PyPDFLoader(str(p)).load()
        except:
            return UnstructuredPDFLoader(str(p)).load()
    
    if suffix in {".txt", ".md"}:
        return TextLoader(str(p), encoding="utf-8").load()
    
    if suffix == ".csv":
        return CSVLoader(file_path=str(p)).load()
    
    if suffix in {".png", ".jpg", ".jpeg"}:
        return UnstructuredImageLoader(str(p)).load()
    return []


def ingest_files(files: List[str], namespace: str):
    docs = []
    for f in files:
        loaded = load_file(f)
        print(f"[INGEST] Loaded {len(loaded)} docs from {f}")
        docs.extend(loaded)

    if not docs:
        raise RuntimeError("No text extracted from uploaded files")

    chunks = splitter.split_documents(docs)
    if not chunks:
        raise RuntimeError("No chunks created")

    embeddings = get_embeddings()
    index = get_pinecone_index()

    vectors = []
    for c in chunks:
        vectors.append((
            str(uuid.uuid4()),
            embeddings.embed_query(c.page_content),
            {
                "text": c.page_content,
                "source": c.metadata.get("source", "unknown"),
                "page": c.metadata.get("page", -1),
            }
        ))

    print("[DEBUG] Total pages loaded:", len(docs))
    index.upsert(vectors=vectors, namespace=namespace)
    print(f"[INGEST] {len(vectors)} vectors stored in namespace {namespace}")
    return len(vectors)


# ---------- RETRIEVAL ----------
def retrieve_context(
        question: str, 
        namespace: str, 
        top_k: int = 5):
    
    """
    Retrieve relevant document chunks from Pinecone.

    Returns:
    - display_contexts: formatted chunks for LLM prompting
    - raw_texts: plain text chunks for embedding similarity
    """
    
    embeddings = get_embeddings()
    index = get_pinecone_index()

    if index is None:
        print("[RETRIEVE] Pinecone index not available")
        return [], []
    
     # 2️⃣ Namespace existence check (FIXED)
    ns_stats = index.describe_index_stats().get("namespaces", {})
    if namespace not in ns_stats:
        print(f"[RETRIEVE] Namespace '{namespace}' does not exist")
        return [], []
    
    # 3️⃣ Embed the query
    query_emb = embeddings.embed_query(question)

    # 4️⃣ Query Pinecone
    res = index.query(vector=query_emb, 
                      top_k=top_k, 
                      include_metadata=True, 
                      namespace=namespace)
    matches = res.get("matches", [])
    if not matches:
        print("[RETRIEVE] No matches found")
        return [], []
    
    # 5️⃣ Build outputs
    display_contexts, raw_texts = [], []
    for m in matches:
        meta = m.get("metadata", {})
        text = meta.get("text", "")
        page = meta.get("page", "N/A")
        source = meta.get("source", "unknown")
        score = m.get("score", 0.0)

        if not text.strip():
            continue
        raw_texts.append(text)
        display_contexts.append(f"[Source: {source} | Page: {page} | Score: {score:.3f}]\n{text}")

    print(f"[RETRIEVE] Retrieved {len(raw_texts)} chunks (top_k={top_k})")
    return display_contexts, raw_texts


# ---------- GENERATION ----------
def generate_answer(question: str, contexts: List[str]) -> str:
    prompt = f"""
        Answer strictly using the context.
        If not present, say "Not found in documents".

        Context:
        {chr(10).join(contexts)}

        Question: {question}
        """
    return call_generator(prompt)

# ==========================================================
# 🔹 HALLUCINATION DETECTION
# ==========================================================

def split_sentences(text: str) -> List[str]:
    sentences = re.split(r'(?<=[.!?]) +', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def detect_hallucination(
    answer: str,
    raw_contexts: List[str],
    sentence_threshold: float = 0.55,
    ratio_threshold: float = 0.3
) -> Dict:

    embeddings = get_embeddings()

    sentences = split_sentences(answer)
    if not sentences:
        return {
            "hallucinated": True,
            "hallucination_ratio": 1.0,
            "unsupported_sentences": [],
            "supported_sentences": [],
            "sentence_scores": []
        }

    doc_embs = [embeddings.embed_query(c) for c in raw_contexts]
    supported = []
    unsupported = []
    sentence_scores = []

    for sentence in sentences:
        s_emb = embeddings.embed_query(sentence)
        sims = cosine_similarity([s_emb], doc_embs)[0]
        max_sim = float(np.max(sims))
        sentence_scores.append((sentence, round(max_sim, 4)))

        if max_sim >= sentence_threshold:
            supported.append(sentence)
        else:
            unsupported.append(sentence)

    hallucination_ratio = len(unsupported) / len(sentences)
    hallucinated = hallucination_ratio > ratio_threshold

    return {
        "hallucinated": hallucinated,
        "hallucination_ratio": round(hallucination_ratio, 4),
        "unsupported_sentences": unsupported,
        "supported_sentences": supported,
        "sentence_scores": sentence_scores
    }


# ==========================================================
# 🔹 FINAL EVALUATION
# ==========================================================

def evaluate_answer(
    question: str,
    answer: str,
    raw_contexts: List[str],
    retrieval_scores: List[float],
    threshold: float = 0.65
) -> Dict:

    embeddings = get_embeddings()

    q_emb = embeddings.embed_query(question)
    a_emb = embeddings.embed_query(answer)
    doc_embs = [embeddings.embed_query(c) for c in raw_contexts]

    q_doc_sims = cosine_similarity([q_emb], doc_embs)[0]
    a_doc_sims = cosine_similarity([a_emb], doc_embs)[0]
    q_a_sim = cosine_similarity([q_emb], [a_emb])[0][0]

    max_q_doc = float(np.max(q_doc_sims))
    max_a_doc = float(np.max(a_doc_sims))
    retrieval_conf = float(np.mean(retrieval_scores)) if retrieval_scores else 0.0

    hallucination_report = detect_hallucination(answer, raw_contexts)

    hallucination_penalty = hallucination_report["hallucination_ratio"]

    final_confidence = (
        0.35 * max_q_doc +
        0.35 * max_a_doc +
        0.2 * q_a_sim +
        0.1 * retrieval_conf
    ) * (1 - hallucination_penalty)

    valid = final_confidence >= threshold and not hallucination_report["hallucinated"]

    return {
        "valid": valid,
        "confidence": round(final_confidence, 4),
        "metrics": {
            "question_doc_similarity": round(max_q_doc, 4),
            "answer_doc_similarity": round(max_a_doc, 4),
            "question_answer_similarity": round(q_a_sim, 4),
            "retrieval_confidence": round(retrieval_conf, 4),
        },
        "hallucination_report": hallucination_report
    }
