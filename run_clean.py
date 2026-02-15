#!/usr/bin/env python3
import os
import sys
import warnings
import subprocess

# Set thread safety FIRST
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

print("\n" + "=" * 70)
print("🚀 RAG Bot – Clean Startup (Thread-Safe Mode)")
print("=" * 70)
print("📱 Starting Streamlit at http://localhost:8501\n")

subprocess.run(
    [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--logger.level=error",
        "--client.showErrorDetails=false",
    ],
    env=os.environ.copy(),
)