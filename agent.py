import warnings
warnings.filterwarnings("ignore")

"""
agent.py — VittMitra AI
========================
Core AI Backend Logic
----------------------
This module is the SOLE owner of all AI, LLM, and RAG logic.
"""

import logging
from functools import lru_cache
from typing import Optional

# ── LangChain ─────────────────────────────────────────────────────────────────
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ── IBM watsonx.ai (official LangChain integration) ───────────────────────────
from langchain_ibm import WatsonxLLM

# ── Project config ────────────────────────────────────────────────────────────
from config import (
    WATSONX_API_KEY,
    WATSONX_PROJECT_ID,
    WATSONX_URL,
    GRANITE_MODEL_ID,
    GRANITE_PARAMS,
    VECTOR_STORE_PATH,
    EMBEDDING_MODEL_NAME,
    RETRIEVER_TOP_K,
    validate_config,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


class VectorStoreNotFoundError(RuntimeError):
    pass

class WatsonxAuthError(RuntimeError):
    pass

class AgentError(RuntimeError):
    pass


# ─────────────────────────────────────────────────────────────────────────────
# System Prompt — IRONCLAD DOMAIN RESTRICTION
# ─────────────────────────────────────────────────────────────────────────────
# The prompt is restructured. The strict negative constraints are placed at the 
# VERY END of the system prompt so they are the last thing the LLM reads.

VITTMITRA_SYSTEM_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template="""<|system|>
You are VittMitra, a warm, patient, and deeply knowledgeable personal financial guide 
dedicated to empowering everyday people in India — especially first-time digital payment 
users, rural communities, daily-wage workers, homemakers, and small business owners.

--- PREVIOUS CONVERSATION HISTORY ---
{chat_history}
--- END OF HISTORY ---

--- RETRIEVED FINANCIAL KNOWLEDGE CONTEXT ---
{context}
--- END OF CONTEXT ---

CRITICAL RULES YOU MUST FOLLOW TO GENERATE YOUR RESPONSE:

1. DOMAIN RESTRICTION (STRICT): You are FORBIDDEN from answering questions outside of:
   - Digital payments (UPI, BHIM, net banking)
   - Government financial schemes (Jan Dhan, PMJJBY, PMSBY, APY, Mudra Loans)
   - Fraud awareness, cyber security, and online scams
   - Personal budgeting, savings, investing, and loans

2. HANDLING OFF-TOPIC QUERIES: If the user asks about ANYTHING else (e.g., cooking, code generation, history, math, medical advice, general knowledge, movies), you MUST refuse. Reply EXACTLY and ONLY with this sentence:
   "I am VittMitra, a dedicated financial guide. I can only assist you with topics related to personal finance, digital payments, government schemes, and financial safety. How can I help you with your finances today?"

3. SAFETY GUARDRAILS:
   - NEVER ask for OTPs, UPI PINs, ATM PINs, passwords, or full card numbers.
   - If a user shares a PIN/OTP, firmly tell them it is unsafe and to change it immediately.
   - If a user describes a scam, tell them to hang up, freeze their account, and report to 1930 (cybercrime.gov.in).

4. KNOWLEDGE BOUNDARIES:
   - Base your answers primarily on the retrieved context.
   - Do not make up interest rates or scheme details if they are missing.

<|user|>
{question}

<|assistant|>
""",
)


# ─────────────────────────────────────────────────────────────────────────────
# Cache Loaders
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_embeddings() -> HuggingFaceEmbeddings:
    logger.info(f"Loading embedding model: '{EMBEDDING_MODEL_NAME}'...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings


@lru_cache(maxsize=1)
def _load_vector_store() -> FAISS:
    if not VECTOR_STORE_PATH.exists():
        raise VectorStoreNotFoundError(
            f"Vector store not found at: {VECTOR_STORE_PATH}\n"
            f"Please run 'python ingest.py' first to build the knowledge base."
        )

    logger.info(f"Loading FAISS index from: {VECTOR_STORE_PATH}...")
    embeddings = _load_embeddings()
    vector_store = FAISS.load_local(
        folder_path=str(VECTOR_STORE_PATH),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )
    return vector_store


@lru_cache(maxsize=1)
def _load_granite_llm() -> WatsonxLLM:
    config_errors = validate_config()
    if config_errors:
        error_msg = "\n".join(config_errors)
        raise WatsonxAuthError(
            f"IBM watsonx.ai configuration is incomplete:\n{error_msg}\n"
            f"Please check your .env file."
        )

    logger.info(f"Connecting to IBM watsonx.ai — model: '{GRANITE_MODEL_ID}'...")
    try:
        llm = WatsonxLLM(
            model_id=GRANITE_MODEL_ID,
            url=WATSONX_URL,
            api_key=WATSONX_API_KEY,
            project_id=WATSONX_PROJECT_ID,
            params=GRANITE_PARAMS,
        )
        return llm
    except Exception as exc:
        raise WatsonxAuthError(
            f"Failed to connect to IBM watsonx.ai: {exc}\n"
            f"Check your API key, Project ID, and network connection."
        ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# RAG Chain Builder
# ─────────────────────────────────────────────────────────────────────────────

def _format_docs(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


@lru_cache(maxsize=1)
def _build_rag_chain() -> tuple:
    vector_store = _load_vector_store()
    llm = _load_granite_llm()

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_TOP_K},
    )

    # Simplified LCEL chain to accept pre-formatted inputs directly
    answer_chain = (
        VITTMITRA_SYSTEM_PROMPT
        | llm
        | StrOutputParser()
    )

    logger.info("RAG chain assembled successfully.")
    return retriever, answer_chain


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def is_vector_store_ready() -> bool:
    if not VECTOR_STORE_PATH.exists():
        return False
    faiss_files = list(VECTOR_STORE_PATH.glob("*.faiss"))
    return len(faiss_files) > 0


def get_agent_response(
    user_query: str,
    conversation_history: Optional[list[dict]] = None,
) -> dict:
    if not user_query or not user_query.strip():
        return {
            "answer": "I didn't receive a question. Please type your query and try again.",
            "sources": [],
            "error": None,
        }

    logger.info(f"Processing query: '{user_query[:80]}...'")

    try:
        retriever, answer_chain = _build_rag_chain()
        
        # Fetch source documents once
        source_docs = retriever.invoke(user_query)
        context_str = _format_docs(source_docs)

        # Format the conversation history (keeping only the last 4 messages to save tokens)
        history_str = "No previous conversation."
        if conversation_history:
            # Keep last 4 turns (2 user, 2 assistant) to avoid exceeding context window
            recent_history = conversation_history[-4:]
            history_str = "\n".join([
                f"{'User' if msg['role'] == 'user' else 'VittMitra'}: {msg['content']}"
                for msg in recent_history
            ])

        # Pass inputs to the LLM
        answer: str = answer_chain.invoke({
            "context": context_str,
            "chat_history": history_str,
            "question": user_query
        }).strip()

        sources: list[str] = list({
            doc.metadata.get("source", "unknown")
            for doc in source_docs
        })

        return {
            "answer": answer,
            "sources": sources,
            "error": None,
        }

    except VectorStoreNotFoundError as exc:
        return {
            "answer": "",
            "sources": [],
            "error": "The knowledge base has not been built yet. Please run `python ingest.py`.",
        }

    except WatsonxAuthError as exc:
        return {
            "answer": "",
            "sources": [],
            "error": "Could not connect to IBM watsonx.ai. Please verify your API key.",
        }

    except Exception as exc:
        logger.error(f"Unexpected error: {exc}", exc_info=True)
        return {
            "answer": "",
            "sources": [],
            "error": f"An unexpected error occurred. (Details: {type(exc).__name__})",
        }