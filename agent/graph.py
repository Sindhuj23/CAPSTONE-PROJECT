"""LangGraph workflow: predict -> retrieve -> respond."""

from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.state import AgentState

DISCLAIMER = (
    "Research prototype only. This is not a medical diagnosis. "
    "Consult a qualified dermatologist."
)
LOW_SCORE = 60  # simple rule, not clinically validated


def create_agent_graph(image_predictor, retriever=None, response_generator=None, structured_predictor=None):

    def predict(state: AgentState) -> dict[str, Any]:
        image = image_predictor(state["image_bytes"])
        flags = []
        if image["score_percent"] < LOW_SCORE:
            flags.append("The model score is low, so treat this result as uncertain.")

        structured, structured_status, agreement = None, "not_provided", "not_comparable"
        inputs = state.get("structured_inputs")
        if inputs and structured_predictor:
            structured = structured_predictor(inputs)
            structured_status = "completed"
            same = structured["predicted_class"] == image["predicted_class"]
            agreement = "agreement" if same else "disagreement"
            if not same:
                flags.append("The image and structured models disagree.")

        return {
            "image_result": image,
            "structured_result": structured,
            "structured_status": structured_status,
            "agreement_status": agreement,
            "uncertainty_status": "flagged" if flags else "no_flags",
            "uncertainty_flags": flags,
        }

    def retrieve(state: AgentState) -> dict[str, Any]:
        passages = []
        if retriever:
            try:
                passages = retriever(state.get("question", ""), state["image_result"]["predicted_disease"])
            except Exception as exc:
                print(f"Retrieval failed: {type(exc).__name__}: {exc}")
        # Only keep passages that can be attributed to a source.
        return {"retrieved_passages": [p for p in passages if p.get("source")]}

    def respond(state: AgentState) -> dict[str, Any]:
        image = state["image_result"]
        passages = state.get("retrieved_passages", [])
        explanation, mode = None, "deterministic_fallback"

        if response_generator:
            try:
                explanation, mode = response_generator(dict(state)), "llm"
            except Exception as exc:
                print(f"Groq failed: {type(exc).__name__}: {exc}")

        if not explanation:
            mode = "deterministic_fallback"
            explanation = (
                f"The model's output is {image['predicted_disease']} "
                f"(score {image['score_percent']}%). The AI explanation is unavailable."
            )

        sources = {p["source"].get("url"): p["source"] for p in passages}

        return {
            "final_response": {
                **image,
                "image_prediction": image,
                "structured_prediction": state.get("structured_result"),
                "structured_status": state["structured_status"],
                "agreement_status": state["agreement_status"],
                "uncertainty_flags": state["uncertainty_flags"],
                "retrieved_passages": passages,
                "sources": list(sources.values()),
                "explanation": explanation,
                "response_mode": mode,
                "disclaimer": DISCLAIMER,
            }
        }

    builder = StateGraph(AgentState)
    builder.add_node("predict", predict)
    builder.add_node("retrieve", retrieve)
    builder.add_node("respond", respond)
    builder.add_edge(START, "predict")
    builder.add_edge("predict", "retrieve")
    builder.add_edge("retrieve", "respond")
    builder.add_edge("respond", END)
    return builder.compile()
