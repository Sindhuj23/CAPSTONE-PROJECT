"""Typed state shared by the LangGraph workflow."""

from typing import Any, NotRequired, TypedDict


class SourceReference(TypedDict):
    title: str
    publisher: str
    url: str
    retrieved_at: str


class RetrievedPassage(TypedDict):
    text: str
    source: SourceReference


class AgentState(TypedDict):
    """Data passed between nodes; unavailable model outputs remain explicit."""

    image_bytes: bytes
    question: str
    structured_inputs: NotRequired[dict[str, Any] | None]
    image_result: NotRequired[dict[str, Any] | None]
    structured_result: NotRequired[dict[str, Any] | None]
    structured_status: NotRequired[str]
    agreement_status: NotRequired[str]
    uncertainty_status: NotRequired[str]
    uncertainty_flags: NotRequired[list[str]]
    retrieved_passages: NotRequired[list[RetrievedPassage]]
    retrieval_status: NotRequired[str]
    explanation: NotRequired[str]
    professional_care_guidance: NotRequired[str]
    response_mode: NotRequired[str]
    errors: NotRequired[list[str]]
    final_response: NotRequired[dict[str, Any]]
