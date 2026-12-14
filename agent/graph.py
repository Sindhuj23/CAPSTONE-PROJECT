"""LangGraph workflow: predict -> retrieve -> respond."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph


class GraphState(TypedDict, total=False):
    image_bytes: bytes
    question: str
    image_result: dict
    retrieved_passages: list
    uncertainty_status: str
    uncertainty_flags: list
    final_response: dict


def create_agent_graph(image_predictor, retriever, response_generator=None):

    def predict(state: GraphState) -> dict[str, Any]:
        result = image_predictor(state["image_bytes"])
        flags = []
        if result["score_percent"] < 60:  # simple rule, not clinically validated
            flags.append("low_model_score")
        return {
            "image_result": result,
            "uncertainty_status": "flagged" if flags else "no_flags",
            "uncertainty_flags": flags,
        }

    def retrieve(state: GraphState) -> dict[str, Any]:
        disease = state["image_result"]["predicted_disease"]
        query = f"{disease}. {state.get('question', '')}"
        try:
            search = getattr(retriever, "retrieve", retriever)
            passages = list(search(query))
        except Exception as exc:
            print(f"Retrieval failed: {type(exc).__name__}: {exc}")
            passages = []
        return {"retrieved_passages": passages}

    def respond(state: GraphState) -> dict[str, Any]:
        result = state["image_result"]
        passages = state.get("retrieved_passages", [])
        explanation = None

        if response_generator is not None:
            try:
                explanation = response_generator(dict(state))
            except Exception as exc:
                print(f"Groq failed: {type(exc).__name__}: {exc}")

        if not explanation:
            explanation = (
                f"The model's output is {result['predicted_disease']} "
                f"(score {result['score_percent']}%). The AI explanation "
                "is unavailable. This is not a diagnosis. Please consult "
                "a qualified dermatologist."
            )

        sources = [p.get("source", {}) for p in passages]

        return {
            "final_response": {
                **result,
                "explanation": explanation,
                "sources": sources,
                "uncertainty_flags": state["uncertainty_flags"],
            }
        }

    builder = StateGraph(GraphState)
    builder.add_node("predict", predict)
    builder.add_node("retrieve", retrieve)
    builder.add_node("respond", respond)
    builder.add_edge(START, "predict")
    builder.add_edge("predict", "retrieve")
    builder.add_edge("retrieve", "respond")
    builder.add_edge("respond", END)
    return builder.compile()
