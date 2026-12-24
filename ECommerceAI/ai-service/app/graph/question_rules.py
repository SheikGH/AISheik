"""
Fast keyword rules that pick a route for a customer question (used by the LangGraph router).

What this file does:
  1) Classifies a question into "rag", "mcp", "mixed", or "general" with plain keyword rules
  2) For mixed questions, splits out the catalog part and the policy part when possible
  3) Holds the fixed fallback texts shown when MCP or ChromaDB is unavailable

Why keyword rules first:
  - Fast (zero extra LLM calls for clear questions)
  - Predictable and easy to test
  - Ambiguous questions that match no rule are sent to the structured LLM router (nodes.py)

This file replaces the old app/services/chat_router.py. The routing pipeline itself now lives
in the LangGraph workflow (app/graph/workflow.py), so the rules are kept here only once.
"""

# Cell 1: imports, route patterns, and fallback texts
import re

from app.graph.state import ChatRoute

# Signals that the customer is asking about store policies / FAQ knowledge (ChromaDB RAG)
RAG_PATTERN = re.compile(
    r"\b("
    r"returns?|refunds?|return\s+policy|refund\s+policy|damaged|exchange|"
    r"warrant(?:y|ies)|polic(?:y|ies)|faq|"
    r"shipping|deliver(?:y|ies)?|shipments?|dispatch|"
    r"payments?|receipts?|checkout|"
    r"passwords?|forgot\s+password|reset\s+(?:my\s+)?password|"
    r"create\s+an?\s+account|delete\s+(?:my\s+)?account|update\s+(?:my\s+)?profile|"
    r"track\s+(?:my\s+)?(?:order|shipment)|cancel\s+(?:my\s+)?order|"
    r"order\s+confirmed|what\s+does\s+processing\s+mean"
    r")\b",
    re.IGNORECASE,
)

# Signals that the customer is asking about live store catalog data (MCP -> ASP.NET Core API)
# Note: bare "product" alone is intentionally NOT matched so "Can I return a damaged product?" stays "rag".
MCP_PATTERN = re.compile(
    r"\b("
    r"available|availability|in\s+stock|out\s+of\s+stock|stock|inventory|"
    r"prices?|pricing|cost|how\s+much|"
    r"categor(?:y|ies)|catalog|browse|"
    r"(?:what|which|list|show|find|search)\s+(?:all\s+)?products|"
    r"product\s+details|product\s+id|product\s*#?\s*\d+|"
    r"laptops?|mobiles?|smartphones?|phones?|headphones?|earbuds?|"
    r"electronics|books?|clothing|apparel|shirts?|jackets?|shoes?|"
    r"tablets?|monitors?|keyboards?|mouse|mice|cameras?|watch(?:es)?|"
    # Ownership-scoped order tools (ai-service-bound; not FAQ how-to tracking).
    # Use plural "orders" for "my orders" so "How can I track my order?" stays RAG.
    r"my\s+orders\b|order\s+history|"
    r"(?:show|list|find)\s+(?:me\s+)?(?:my\s+)?orders\b|"
    r"status\s+of\s+(?:my\s+)?order|"
    r"order\s+(?:#|number\s+|id\s+)?\d+"
    r")\b",
    re.IGNORECASE,
)

CLAUSE_SPLIT_PATTERN = re.compile(
    r"\s*(?:\band\b|\balso\b|\bplus\b|\bas well as\b|[;?])\s*",
    re.IGNORECASE,
)

# Fixed texts shown to the customer when a live service is down (the model is not asked to invent these)
MCP_UNAVAILABLE_REPLY = (
    "I could not access live store catalog data right now. "
    "Please try again in a moment or browse the catalog directly."
)

RAG_UNAVAILABLE_REPLY = (
    "I could not access the store FAQ knowledge base right now. "
    "Please try again in a moment or contact support."
)


# Cell 2: classify a question into "rag", "mcp", "mixed", or "general"
# Example:
#   "What is the return policy?"                                  -> "rag"
#   "What laptops are available?"                                 -> "mcp"
#   "Show me available laptops and explain the return policy."    -> "mixed"
#   "Hi there!"                                                   -> "general"
def classify_question(question: str) -> ChatRoute:
    # Step 1: check whether the question contains FAQ/policy signals and/or live catalog signals
    needs_rag = bool(RAG_PATTERN.search(question))
    needs_mcp = bool(MCP_PATTERN.search(question))

    # Step 2: pick the exact route
    if needs_rag and needs_mcp:
        return "mixed"
    if needs_mcp:
        return "mcp"
    if needs_rag:
        return "rag"
    return "general"


# Cell 3: split a mixed question into focused MCP and RAG sub-questions when possible
# Why: "Show me available laptops and explain the return policy."
#   -> mcp_question = "Show me available laptops"
#   -> rag_question = "explain the return policy"
#   Sending focused parts improves ChromaDB retrieval scores and prevents llama3.2:3b confusion.
def split_mixed_question(question: str) -> tuple[str, str]:
    # Step 1: split on natural conjunctions ("and", "also", ";", "?")
    clauses = [part.strip(" ,.") for part in CLAUSE_SPLIT_PATTERN.split(question) if part.strip(" ,.")]

    # Step 2: collect clauses belonging to each side
    mcp_clauses = [clause for clause in clauses if MCP_PATTERN.search(clause) and not RAG_PATTERN.search(clause)]
    rag_clauses = [clause for clause in clauses if RAG_PATTERN.search(clause) and not MCP_PATTERN.search(clause)]

    # Step 3: use focused sub-questions when found, otherwise fall back to the full question
    mcp_question = ". ".join(mcp_clauses) if mcp_clauses else question
    rag_question = ". ".join(rag_clauses) if rag_clauses else question
    return mcp_question, rag_question
