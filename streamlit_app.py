import os
import streamlit as st
import uuid

# Environment tweaks for thread safety
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from app.pinecone import get_pinecone_index
from app.graph import graph        
from app.rag_pipeline import ingest_files

st.set_page_config(page_title="RAG Bot", layout="wide")
st.title("🤖 Self-Healing Bot")

# ---------------- Session State ----------------
if "pinecone" not in st.session_state:
    st.session_state.pinecone = get_pinecone_index()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("📁 Upload Documents")
    if st.session_state.pinecone:
        st.success("✓ Pinecone connected")
    else:
        st.error("✗ Pinecone not available")

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("📤 Ingest Files"):
        progress = st.empty()
        try:
            temp_paths = []
            for f in uploaded_files:
                path = f"temp_{f.name}"
                with open(path, "wb") as file:
                    file.write(f.getbuffer())
                temp_paths.append(path)

            progress.info(f"📝 Ingesting {len(temp_paths)} file(s)...")
            ingest_files(temp_paths, st.session_state.session_id)

            for p in temp_paths:
                os.remove(p)

            progress.success("✅ Files ingested successfully!")
        except Exception as e:
            progress.error(f"❌ Error: {e}")

# ---------------- Chat Section ----------------
st.subheader("💬 Chat with RAG Bot")

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
prompt = st.chat_input("Ask a question...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Placeholder for “thinking”
    thinking_box = st.empty()
    thinking_box.info("🧠 Thinking... reasoning in progress...")

    # ---------------- Run LangGraph Workflow ----------------
    try:
        # Initialize the state for LangGraph
        initial_state = {
            "question": prompt,
            "namespace": st.session_state.session_id,

            # ---- REQUIRED INITIAL STATE ----
            "raw_texts": [],
            "contexts": [],
            "evaluations": [],
            "hallucinations": [],
            "reasoning_trace": [],

            "validated": False,
            "evaluated": False,
            "hallucinated": False,

            "quality_score": 0.0,
            "final_confidence": 0.0,
            "retry_count": 0  
        }

        result = graph.invoke(initial_state)

        # ---------------- Done Thinking ----------------
        thinking_box.empty()

        # Display answer
        with st.chat_message("assistant"):
            answer = result.get("answer", "⚠️ No answer generated.")
            st.markdown(answer)

            # Display evaluation & hallucination
            st.subheader("Evaluation")
            # st.json(result.get("evaluations", {}))
            st.json(result.get("evaluations", [{}])[-1] if result.get("evaluations") else {})


            st.subheader("Hallucination")
            # st.json(result.get("hallucinations", {}))
            st.json(result.get("hallucinations", [{}])[-1] if result.get("hallucinations") else {})


            # Display final confidence
            st.caption(f"Confidence: {result.get('final_confidence', 0.0):.0%}")

            # Optional: Show reasoning trace
            st.subheader("Reasoning Trace")
            for step in result.get("reasoning_trace", []):
                st.write(step)

    except Exception as e:
        thinking_box.error(f"❌ Error: {e}")
        st.session_state.messages.append(
            {"role": "assistant", "content": f"❌ Error: {e}"}
        )
    else:
        # Save assistant message
        st.session_state.messages.append({"role": "assistant", "content": answer})






# """RAG Bot Streamlit App - Simple and Deadlock-Free"""

# # MUST set before any other imports
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# import os
# import warnings
# warnings.filterwarnings("ignore")

# import streamlit as st
# from pathlib import Path
# import tempfile
# import uuid

# st.set_page_config(page_title="RAG Bot", layout="wide")

# # Import AFTER setting page config
# from app.pinecone import get_pinecone_index
# from app.rag_pipeline import ingest_files, retrieve_context, generate_answer, rag_with_self_healing

# st.title("🤖 RAG Bot")

# # Initialize session state
# if "pinecone" not in st.session_state:
#     st.session_state.pinecone = get_pinecone_index()

# # no more mixing previous files 
# if "session_id" not in st.session_state:
#     st.session_state.session_id = str(uuid.uuid4())


# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # Sidebar
# with st.sidebar:
#     st.header("📁 Upload Documents")
    
#     if st.session_state.pinecone:
#         st.success("✓ Pinecone connected")
#     else:
#         st.error("✗ Pinecone not available")
    
#     uploaded_files = st.file_uploader(
#         "Upload PDF or TXT files",
#         type=["pdf", "txt"],
#         accept_multiple_files=True,
#     )
    
#     if uploaded_files and st.button("📤 Ingest Files"):
#         progress_placeholder = st.empty()
#         status_placeholder = st.empty()
        
#         try:
#             progress_placeholder.info("⏳ Preparing files...")
#             temp_paths = []
#             for file in uploaded_files:
#                 path = Path(tempfile.gettempdir()) / file.name
#                 with open(path, "wb") as f:
#                     f.write(file.getbuffer())
#                 temp_paths.append(str(path))
            
#             status_placeholder.info(f"📝 Ingesting {len(temp_paths)} file(s)...\nThis may take a minute for large files.")
#             # ingest_files(temp_paths)
#             ingest_files(temp_paths, st.session_state.session_id)
            
#             for p in temp_paths:
#                 Path(p).unlink()
            
#             progress_placeholder.empty()
#             status_placeholder.success("✅ Files ingested successfully!")
#         except Exception as e:
#             progress_placeholder.empty()
#             status_placeholder.error(f"❌ Error: {str(e)}")

# # Chat section
# st.subheader("💬 Chat")

# # Display chat history
# for msg in st.session_state.messages:
#     with st.chat_message(msg["role"]):
#         st.markdown(msg["content"])

# # Chat input
# prompt = st.chat_input("Ask a question...")


# if prompt:
#     # Add user message
#     st.session_state.messages.append({"role": "user", "content": prompt})
#     with st.chat_message("user"):
#         st.markdown(prompt)

#     # Assistant response
#     with st.chat_message("assistant"):
#         with st.spinner("🔍 Searching documents and generating answer..."):
#             try:
#                 # result = rag_with_self_healing(prompt)
#                 result = rag_with_self_healing(
#                     prompt,
#                     st.session_state.session_id
#                 )

#                 answer = result.get("answer", "⚠️ No answer generated.")
#                 hallucination = result.get("hallucination", {})

#                 is_hallucinated = hallucination.get("hallucinated", True)
#                 confidence = hallucination.get("confidence", 0.0)
#                 reason = hallucination.get("reason", "Unknown")

#             except Exception as e:
#                 answer = f"❌ Error generating answer: {str(e)}"
#                 is_hallucinated = True
#                 confidence = 0.0
#                 reason = "Runtime failure"

#             # Show answer
#             st.markdown(answer)

#             # Show hallucination status
#             if is_hallucinated:
#                 st.warning(f"⚠️ Possible hallucination\n\n**Reason:** {reason}")
#             else:
#                 st.success("✅ Answer grounded in documents")

#             st.caption(f"Confidence: {confidence:.0%}")

#     # Save assistant message
#     st.session_state.messages.append(
#         {"role": "assistant", "content": answer}
#     )