# app/memory.py
import json
from pathlib import Path

MEMORY_FILE = Path("memory.json")

def load_memory():
    if MEMORY_FILE.exists():
        return json.load(open(MEMORY_FILE, "r"))
    return {}

def save_memory(memory):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)

def add_verified_answer(question, answer, confidence):
    memory = load_memory()
    memory[question] = {"answer": answer, "confidence": confidence}
    save_memory(memory)

def get_verified_answer(question):
    memory = load_memory()
    return memory.get(question)