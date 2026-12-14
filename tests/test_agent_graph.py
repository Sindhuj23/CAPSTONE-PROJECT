"""Tests for the LangGraph orchestration (requires requirements-phase3.txt)."""

import pytest

pytest.importorskip("langgraph")

from agent.graph import create_agent_graph


def _image_predictor(_image_bytes):
    return {
        "predicted_class": "nv",
        "predicted_disease": "Melanocytic Nevi",
        "score_percent": 80.0,
        "class_probabilities": {"Melanocytic Nevi": 80.0, "Melanoma": 20.0},
    }


def test_image_only_workflow_uses_explicit_missing_model_status():
    graph = create_agent_graph(image_predictor=_image_predictor)
    result = graph.invoke({"image_bytes": b"test-image", "question": "What does this result mean?"})

    response = result["final_response"]
    assert response["image_prediction"]["predicted_class"] == "nv"
    assert response["structured_prediction"] is None
    assert response["structured_status"] == "not_provided"
    assert response["response_mode"] == "deterministic_fallback"
    assert "not a medical diagnosis" in response["disclaimer"].lower()


def test_disagreement_is_reported_without_selecting_a_winner():
    def structured_predictor(_inputs):
        return {"predicted_class": "mel", "predicted_disease": "Melanoma"}

    graph = create_agent_graph(
        image_predictor=_image_predictor,
        structured_predictor=structured_predictor,
    )
    result = graph.invoke({
        "image_bytes": b"test-image",
        "question": "Compare the outputs",
        "structured_inputs": {"age": 45},
    })

    response = result["final_response"]
    assert response["agreement_status"] == "disagreement"
    assert any("disagree" in flag.lower() for flag in response["uncertainty_flags"])
    assert response["image_prediction"]["predicted_class"] == "nv"
    assert response["structured_prediction"]["predicted_class"] == "mel"


def test_retrieved_passages_require_source_metadata():
    def retriever(_query, _predicted):
        return [
            {
                "text": "Educational reference passage.",
                "source": {
                    "title": "Example reference",
                    "publisher": "Example publisher",
                    "url": "https://example.org/reference",
                    "retrieved_at": "2026-11-07",
                },
            },
            {"text": "Unattributed passage", "source": {}},
        ]

    graph = create_agent_graph(image_predictor=_image_predictor, retriever=retriever)
    result = graph.invoke({"image_bytes": b"test-image", "question": "Explain this"})

    passages = result["final_response"]["retrieved_passages"]
    assert len(passages) == 1
    assert passages[0]["source"]["publisher"] == "Example publisher"
