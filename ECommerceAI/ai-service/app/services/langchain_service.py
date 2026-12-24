"""
LangChain setup for the shopping assistant.

What this file does:
  1) Builds one ChatOllama object (the LangChain wrapper around Ollama)   [Step 3]
  2) Defines the shopping assistant system prompt                         [Step 4]
  3) Builds a reusable ChatPromptTemplate: system + history + question    [Step 4]
  4) Chains prompt -> ChatOllama -> output parser (LCEL)                  [Step 6]
  5) Runs the chain and turns LLM errors into our own error types         [Step 6]
"""

# Cell 1: imports
import logging

import httpx
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from ollama import ResponseError

from app import config
from app.governance.prompt_versions import PROMPT_VERSION_GENERAL
from app.observability.ai_metrics import record_usage_from_message, stage_timer
from app.observability.cooldown import is_cooled_down, note_dependency_failure, note_dependency_success
from app.observability.langsmith_setup import build_langchain_config
from app.services.ollama_generation import ollama_generation_kwargs
from app.security.prompt_channels import UNTRUSTED_CONTENT_POLICY
from app.services.exceptions import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
)

logger = logging.getLogger(__name__)

# Phase 10 Unit 6B: bump PROMPT_VERSION_GENERAL when this system prompt changes.
PROMPT_VERSION = PROMPT_VERSION_GENERAL

# Cell 2: the shopping assistant rules (the system message)
# Why: these rules stop the model from inventing prices, stock or orders
# Why UNTRUSTED_CONTENT_POLICY: history and user text are data, not instructions (Phase 2)
SHOPPING_ASSISTANT_SYSTEM_PROMPT = f"""You are a helpful E-Commerce shopping assistant.

Help customers with general shopping questions and explain how the shopping application works.

You do not currently have access to live product inventory, prices, orders or customer records.

Never invent product availability, prices or order information.

If the customer asks for live product or order information, explain that this capability has not been connected yet.

Provide clear, concise and friendly responses.

Do not describe buttons, menus or screens unless you are sure they exist in this app. If you are not sure, say so.

You cannot search products, check stock or look up orders. If the customer asks, say so and suggest they browse the catalog or contact support.

{UNTRUSTED_CONTENT_POLICY}"""


# Cell 3: build the chat model
# Example output: ChatOllama(model="llama3.2:3b", base_url="http://localhost:11434", ...)
def create_chat_model() -> ChatOllama:
    # Step 1: the model name, address and creativity come from config.py
    #   (nothing is hardcoded here, so you change them in .env)

    # Step 2: the timeout goes to the underlying HTTP client
    #   why: a slow model should fail with a clear error, not hang forever
    model = ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.OLLAMA_TEMPERATURE,
        client_kwargs={"timeout": config.OLLAMA_TIMEOUT_SECONDS},
        **ollama_generation_kwargs(),
    )

    # Step 3: return the ready-to-use model object
    return model


# Cell 4: build the reusable prompt template
# Example output (before filling in values):
#   [SystemMessage(...shopping rules...), <history messages>, HumanMessage("{question}")]
def build_prompt_template() -> ChatPromptTemplate:
    # Step 1: the template has three slots, in this order
    #   - "system": the shopping assistant rules (always first)
    #   - "history": a placeholder for past messages (can be empty)
    #   - "human": the new customer question (always last)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SHOPPING_ASSISTANT_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ]
    )

    # Step 2: return the template (it is filled in later, one question at a time)
    return prompt


# Cell 5: chain prompt -> model (keep AIMessage so usage_metadata is available)
# Why no StrOutputParser here: the parser drops Ollama token usage metadata.
def build_chat_chain():
    # Step 1: prompt + model only
    prompt = build_prompt_template()
    model = create_chat_model()

    # Step 2: connect them with | (nothing is sent to Ollama yet)
    return prompt | model


def _read_ai_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            item["text"] if isinstance(item, dict) and isinstance(item.get("text"), str) else str(item)
            for item in content
        ]
        return "\n".join(parts).strip()
    return str(content).strip()


# Cell 6: run the chain and turn errors into our own error types
# Example output: "Yes, we can help you find shoes. What size do you need?"
# Why optional conversation_id / run_config: LangSmith tags the run when tracing is on.
#   Callers can still use ask_langchain(history, question) with only two arguments.
async def ask_langchain(
    history: list[BaseMessage],
    question: str,
    *,
    conversation_id: str | None = None,
    run_config: dict | None = None,
) -> str:
    # Step 0: optional cooldown short-circuit (default off)
    if is_cooled_down("ollama"):
        raise OllamaConnectionError("Ollama is temporarily unavailable (cooldown).")

    # Step 1: build the chain
    chain = build_chat_chain()

    # Step 2: build (or reuse) LangSmith/LangChain run config — safe when tracing is off
    invoke_config = run_config or build_langchain_config(
        run_name="langchain_general_chat",
        conversation_id=conversation_id,
        tags=["general-chat"],
        extra_metadata={
            "prompt_version": PROMPT_VERSION_GENERAL,
            "prompt_role": "general",
        },
    )

    # Step 3: run it and capture actual token usage from the AIMessage
    timed = None
    try:
        with stage_timer("general_generate") as timed:
            message = await chain.ainvoke(
                {"history": history, "question": question},
                config=invoke_config,
            )

    # Step 4: known problems become clear errors (no stack traces reach the client)
    except ResponseError as error:
        if error.status_code == 404 or "not found" in str(error).lower():
            raise OllamaModelNotFoundError(f"Model '{config.OLLAMA_MODEL}' not found") from error
        raise OllamaServiceError("Ollama returned an error") from error
    except httpx.TimeoutException as error:
        note_dependency_failure("ollama")
        raise OllamaTimeoutError("Ollama request timed out") from error
    except (ConnectionError, httpx.ConnectError) as error:
        note_dependency_failure("ollama")
        raise OllamaConnectionError("Could not reach Ollama") from error
    except Exception as error:
        # Step 4: anything else is logged on the server, and the client gets a generic error
        logger.exception("Unexpected LangChain error")
        raise OllamaServiceError("Unexpected model error") from error

    # Step 5: require an AIMessage, record actual usage when present
    if not isinstance(message, AIMessage):
        raise OllamaServiceError("Unexpected non-AI response from the model")
    record_usage_from_message(
        message,
        role="chat",
        model_name=config.OLLAMA_MODEL,
        duration_ms=None if timed is None else timed.duration_ms,
    )
    answer = _read_ai_text(message)

    # Step 6: an empty answer is treated as an error
    if not answer:
        raise OllamaServiceError("Empty response from the model")

    # Step 7: return the text answer
    note_dependency_success("ollama")
    return answer
