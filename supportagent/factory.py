from datetime import date

from . import config
from .agent import SupportAgent
from .chunking import load_chunks
from .llm import ExtractiveLLM
from .retriever import BM25Retriever
from .tools import OrderStore


def build_agent(mode: str = "extractive", today: date = None, chunking: str = None, tickets_path=None) -> SupportAgent:
    retriever = BM25Retriever(load_chunks(config.DOCS_DIR, chunking or config.CHUNKING))
    if mode == "gemini":
        from dotenv import load_dotenv
        load_dotenv()
        from .llm import GeminiLLM
        llm = GeminiLLM()
    elif mode == "extractive":
        llm = ExtractiveLLM()
    else:
        raise ValueError("mode must be 'extractive' or 'gemini'")
    return SupportAgent(llm, retriever, OrderStore(today=today, tickets_path=tickets_path))
