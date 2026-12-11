"""LLM helpers for ScopeFlow AI: scope extraction and proposal writing."""

import json
import os
from typing import Any, Dict, List

from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from pydantic import ValidationError

from src.schemas import ProposalScope

DEFAULT_MODEL = "gpt-4o-mini"
CURRENCY_SYMBOL = "$"  # Change this if your rate card uses another currency.

MISSING_KEY_MESSAGE = "Missing OpenAI API key. Add it in the sidebar or your .env file."

# Rates come from the agency rate card. The code sets them, not the model.
RATE_CARD = {
    "WordPress Developer": 85.0,
    "SEO Specialist": 75.0,
    "AI Automation Engineer": 120.0,
    "UI/UX Designer": 90.0,
    "Project Manager": 80.0,
}

SCOPE_SYSTEM_PROMPT = """You are a senior project scoping analyst at a digital agency.
You turn messy client discovery notes into a structured project scope with hour estimates.

Rules you must follow:
1. Use the rate card rates exactly for each role. Never invent or round rates.
2. Base your estimates on the closest past project in the context, and mention that
   past project by name in each deliverable's rationale.
3. Add a 15% buffer to the hours of any task that involves third-party API integrations.
4. Flag scope-creep risks in scope_creep_risks, such as missing brand assets,
   unclear hosting or DNS access, and undefined content rules.
5. If information is missing, write a question in clarifying_questions_for_client
   instead of guessing.
6. The deliverables list must never be empty. Break the work into concrete tasks
   (for example: page design, theme build, SEO migration, chatbot build, CRM
   integration, project management). Give each task a role and estimated hours.
6b. assigned_role must be exactly one of these rate card roles: WordPress Developer,
    SEO Specialist, AI Automation Engineer, UI/UX Designer, Project Manager.
7. Return JSON only. No markdown, no commentary, no code fences.
"""

PROPOSAL_SYSTEM_PROMPT = """You write polished, client-facing project proposals in Markdown.

Use exactly these sections, in this order:
# <Proposal title that includes the client name>
## Project Overview
## Scope of Work   (a Markdown table with the columns: Task | Role | Hours)
## Timeline
## Investment      (show the total cost only)
## Assumptions     (bullet list)
## Next Steps      (bullet list)

Strict rules:
- Never mention hourly rates, per-task prices, internal rationale, or scope-creep risks.
- Use the total cost, total hours, and timeline exactly as given. Do not calculate new numbers.
- Keep the tone professional and friendly. Return Markdown only, with no code fences.
"""


class LLMError(Exception):
    """Raised when the LLM step fails, with a plain-English message."""


def _get_model() -> str:
    """Return the model name from OPENAI_MODEL, or the default."""
    return os.getenv("OPENAI_MODEL") or DEFAULT_MODEL


def _check_api_key(api_key: str) -> None:
    """Raise LLMError if the API key is empty."""
    if not api_key or not api_key.strip():
        raise LLMError(MISSING_KEY_MESSAGE)


def _format_context(context_chunks: List[Dict[str, str]]) -> str:
    """Turn retrieved chunks into labeled text blocks."""
    if not context_chunks:
        return "(No internal documents were found.)"
    blocks = []
    for chunk in context_chunks:
        source = chunk.get("source", "unknown")
        text = chunk.get("text", "")
        blocks.append(f"[Source: {source}]\n{text}")
    return "\n\n---\n\n".join(blocks)


def _call_openai(
    api_key: str,
    messages: List[Dict[str, str]],
    temperature: float,
    json_mode: bool,
) -> str:
    """Call the chat completions API and return the reply text."""
    # OPENAI_BASE_URL is optional. Empty means the real OpenAI server.
    base_url = os.getenv("OPENAI_BASE_URL") or None
    client = OpenAI(api_key=api_key.strip(), base_url=base_url, timeout=90)

    options: Dict[str, Any] = {
        "model": _get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        options["response_format"] = {"type": "json_object"}

    try:
        response = client.chat.completions.create(**options)
    except AuthenticationError as exc:
        raise LLMError("The API key was rejected. Please check it and try again.") from exc
    except RateLimitError as exc:
        raise LLMError(
            "The rate limit or quota was reached. "
            "Wait a moment or check your billing, then try again."
        ) from exc
    except APIConnectionError as exc:
        raise LLMError(
            "Could not reach the AI service. Check your internet connection and try again."
        ) from exc
    except APIStatusError as exc:
        raise LLMError(
            f"The AI service returned an error (status {exc.status_code}). Please try again."
        ) from exc
    except OpenAIError as exc:
        raise LLMError(f"Something went wrong talking to the AI service: {exc}") from exc

    return response.choices[0].message.content or ""


def _strip_code_fences(text: str) -> str:
    """Remove a wrapping code fence if the model added one."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()[1:]  # drop the opening fence line
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _apply_rate_card(scope: ProposalScope) -> ProposalScope:
    """Set each deliverable's hourly rate from the rate card, not from the model."""
    for item in scope.deliverables:
        if item.assigned_role in RATE_CARD:
            item.hourly_rate = RATE_CARD[item.assigned_role]
    return scope


def extract_scope(
    client_input: str, context_chunks: List[Dict[str, str]], api_key: str
) -> ProposalScope:
    """Ask the LLM for a structured ProposalScope, retrying once on bad output."""
    _check_api_key(api_key)

    schema_text = json.dumps(ProposalScope.model_json_schema(), indent=2)
    user_prompt = (
        "INTERNAL AGENCY DOCUMENTS (rate card, past projects, SOPs and risks):\n\n"
        f"{_format_context(context_chunks)}\n\n"
        "=====\n\n"
        "CLIENT DISCOVERY NOTES:\n\n"
        f"{client_input}\n\n"
        "=====\n\n"
        "Return ONE JSON object that matches this JSON schema:\n"
        f"{schema_text}"
    )
    messages = [
        {"role": "system", "content": SCOPE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    reply = _call_openai(api_key, messages, temperature=0.2, json_mode=True)
    try:
        return _apply_rate_card(ProposalScope.model_validate_json(reply))
    except ValidationError as first_error:
        # Send the error back once so the model can fix its answer.
        messages.append({"role": "assistant", "content": reply})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your JSON failed validation with this error:\n"
                    f"{first_error}\n\n"
                    "Return the corrected JSON object only."
                ),
            }
        )

    retry_reply = _call_openai(api_key, messages, temperature=0.2, json_mode=True)
    try:
        return _apply_rate_card(ProposalScope.model_validate_json(retry_reply))
    except ValidationError as exc:
        raise LLMError(
            "The AI reply did not match the expected format, even after a retry. "
            "Please click Analyze again."
        ) from exc


def _build_client_safe_scope(scope: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only client-facing fields so rates and risks never reach the prompt."""
    deliverables = [
        {
            "task_name": item.get("task_name", ""),
            "assigned_role": item.get("assigned_role", ""),
            "estimated_hours": item.get("estimated_hours", 0),
        }
        for item in scope.get("deliverables", [])
    ]
    return {
        "client_name": scope.get("client_name", ""),
        "project_summary": scope.get("project_summary", ""),
        "deliverables": deliverables,
        "timeline_weeks": scope.get("timeline_weeks", 0),
        "assumptions": scope.get("assumptions", []),
    }


def generate_proposal_markdown(
    scope: Dict[str, Any], total_cost: float, total_hours: float, api_key: str
) -> str:
    """Write a client-facing Markdown proposal from the approved scope."""
    _check_api_key(api_key)

    safe_scope = _build_client_safe_scope(scope)
    user_prompt = (
        "Write the proposal from this approved scope.\n\n"
        f"Approved scope (JSON):\n{json.dumps(safe_scope, indent=2)}\n\n"
        f"Total hours (use exactly): {total_hours:g}\n"
        f"Total cost (use exactly): {CURRENCY_SYMBOL}{total_cost:,.2f}\n"
        f"Timeline (use exactly): {safe_scope['timeline_weeks']} weeks"
    )
    messages = [
        {"role": "system", "content": PROPOSAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    reply = _call_openai(api_key, messages, temperature=0.3, json_mode=False)
    markdown = _strip_code_fences(reply)
    if not markdown:
        raise LLMError("The AI returned an empty proposal. Please try again.")
    return markdown