
# ==========================================
# CUSTOMER RAG - ANSWER GENERATION
# GROQ + GPT-OSS 120B
# ==========================================

import os
import time

from functools import lru_cache
from dotenv import load_dotenv

from langchain_groq import ChatGroq

from app.core.prompts import build_public_customer_prompt_value
from app.core.rag_config import get_rag_settings
from app.core.rag_grounding import (
    DOMAIN_REJECTED_MESSAGE,
    ResponseDecision,
    evaluate_rag_grounding,
    format_document_context,
    is_explicit_out_of_domain,
    log_rag_diagnostics,
)
from app.supabase_retrieval import retrieve_supabase_documents


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(BASE_DIR, ".env"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


# ==========================================
# STEP 1: CREATE GROQ MODEL
# ==========================================

@lru_cache(maxsize=1)
def create_llm():

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing from .env"
        )

    print("Initializing Groq model...")

    model = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
        max_retries=2,
        timeout=60
    )

    return model


# ==========================================
# STEP 2: PREPARE CONTEXT
# ==========================================

def prepare_context(documents, max_chars: int | None = None):
    settings = get_rag_settings()
    budget = max_chars if max_chars is not None else settings.max_context_chars
    return format_document_context(
        documents,
        max_chars=budget,
        include_type=False,
        default_source_name="Customer Knowledge Base",
    )


# ==========================================
# STEP 3: BUILD CUSTOMER PROMPT
# ==========================================

def build_prompt(question, context, grounding_instruction: str = ""):

    return build_public_customer_prompt_value(
        question=question,
        context=context,
        grounding_instruction=grounding_instruction,
    )


# ==========================================
# STEP 4: EXTRACT RESPONSE TEXT
# ==========================================

def extract_answer(response):

    answer = response.content

    if isinstance(answer, list):

        text_parts = []

        for item in answer:

            if isinstance(item, dict):

                if item.get("type") == "text":

                    text_parts.append(
                        item.get("text", "")
                    )

            elif isinstance(item, str):

                text_parts.append(item)

        answer = "\n".join(text_parts)

    if not isinstance(answer, str):

        answer = str(answer)

    return answer.strip()


# ==========================================
# STEP 5: GENERATE CUSTOMER ANSWER
# ==========================================

def generate_answer(question: str):

    question = question.strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    settings = get_rag_settings()

    # --------------------------------------
    # Domain validation for explicit OOD
    # --------------------------------------

    if settings.domain_validation_enabled and is_explicit_out_of_domain(question):
        log_rag_diagnostics(
            role="customer_public",
            source_types=["none"],
            retrieved_doc_count=0,
            accepted_doc_count=0,
            relevance_scores=[],
            decision=ResponseDecision.DOMAIN_REJECTED,
            grounded=False,
            retrieval_time=0.0,
            generation_time=0.0,
        )
        return {
            "answer": DOMAIN_REJECTED_MESSAGE,
            "sources": [],
            "found_context": False,
            "decision": ResponseDecision.DOMAIN_REJECTED.value,
            "grounded": False,
            "missing_topics": [],
            "retrieval_time": 0.0,
            "generation_time": 0,
        }

    # --------------------------------------
    # Retrieve customer knowledge (PUBLIC CUSTOMER ONLY)
    # --------------------------------------

    retrieval_start = time.perf_counter()

    documents = retrieve_supabase_documents(
        question=question,
        role="CUSTOMER",
        top_k=settings.retrieval_top_k,
    )

    retrieval_time = round(
        time.perf_counter() - retrieval_start,
        2
    )

    # --------------------------------------
    # Evaluate domain & retrieval grounding
    # --------------------------------------

    evaluation = evaluate_rag_grounding(
        question=question,
        domain_text=question,
        raw_documents=documents,
        structured_data=None,
        settings=settings,
    )

    if evaluation.decision in (
        ResponseDecision.DOMAIN_REJECTED,
        ResponseDecision.NO_RELEVANT_CONTEXT,
    ) and (evaluation.decision == ResponseDecision.DOMAIN_REJECTED or settings.strict_rag_mode):
        log_rag_diagnostics(
            role="customer_public",
            source_types=["none"],
            retrieved_doc_count=evaluation.raw_doc_count,
            accepted_doc_count=0,
            relevance_scores=evaluation.relevance_scores,
            decision=evaluation.decision,
            grounded=False,
            retrieval_time=retrieval_time,
            generation_time=0.0,
        )
        return {
            "answer": evaluation.fallback_answer,
            "sources": [],
            "found_context": False,
            "decision": evaluation.decision.value,
            "grounded": False,
            "missing_topics": [],
            "retrieval_time": retrieval_time,
            "generation_time": 0,
        }

    # --------------------------------------
    # Prepare context & sources
    # --------------------------------------

    context, sources = prepare_context(
        evaluation.relevant_documents,
        max_chars=settings.max_context_chars,
    )

    # --------------------------------------
    # Build prompt
    # --------------------------------------

    prompt = build_prompt(
        question,
        context,
        grounding_instruction=evaluation.grounding_instruction,
    )

    # --------------------------------------
    # Initialize Groq model
    # --------------------------------------

    model = create_llm()

    # --------------------------------------
    # Generate response
    # --------------------------------------

    generation_start = time.perf_counter()

    response = model.invoke(prompt)

    generation_time = round(
        time.perf_counter() - generation_start,
        2
    )

    # --------------------------------------
    # Extract answer
    # --------------------------------------

    answer = extract_answer(response)

    log_rag_diagnostics(
        role="customer_public",
        source_types=["document"] if sources else ["none"],
        retrieved_doc_count=evaluation.raw_doc_count,
        accepted_doc_count=evaluation.accepted_doc_count,
        relevance_scores=evaluation.relevance_scores,
        decision=evaluation.decision,
        grounded=evaluation.grounded,
        retrieval_time=retrieval_time,
        generation_time=generation_time,
    )

    # --------------------------------------
    # Return final result
    # --------------------------------------

    return {
        "answer": answer,
        "sources": sources,
        "found_context": True,
        "decision": evaluation.decision.value,
        "grounded": evaluation.grounded,
        "missing_topics": evaluation.missing_topics,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time
    }


# ==========================================
# STEP 6: TERMINAL CHAT
# ==========================================

if __name__ == "__main__":

    print("\n=================================")
    print("CUSTOMER RAG ASSISTANT STARTED")
    print("LLM: GROQ GPT-OSS 120B")
    print("=================================")

    print("Type 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":

            print("Assistant stopped.")

            break

        if not question:
            continue

        try:

            result = generate_answer(question)

            print("\nAssistant:")
            print(result["answer"])

            print("\nSources:")

            for source in result["sources"]:

                print(
                    source["source"],
                    "| Page:",
                    source["page"]
                )

            print(
                "\nRetrieval time:",
                result["retrieval_time"],
                "seconds"
            )

            print(
                "Generation time:",
                result["generation_time"],
                "seconds"
            )

        except Exception as error:

            print(
                "\nGeneration Error:",
                str(error)
            )
