# Phase 3: Agentic workflow architecture

## Current implementation boundary

The initial LangGraph orchestration is isolated in `agent/`. It receives an image-prediction service as an injected callable. It does not import, rebuild, retrain, or alter the ViT model. The API integration is a later step after the graph's state transitions have been verified in the target Python 3.11 environment.

## Graph nodes

1. `validate_input`: validates the image bytes and question.
2. `image_prediction`: calls the injected existing image-prediction service.
3. `structured_prediction`: calls a separately verified structured-data model only when one is supplied; otherwise records `model_unavailable` or `not_provided`.
4. `compare_predictions`: records agreement, disagreement, or not-comparable. A top-two score margin below 10 percentage points is a workflow heuristic only, not calibrated uncertainty.
5. `retrieve_knowledge`: calls an injected retriever and accepts only passages with title, publisher, URL and retrieval date metadata.
6. `generate_response`: calls an injected response generator when configured; otherwise emits an explicitly identified deterministic fallback.
7. `validate_response`: creates the final structured response and research-only disclaimer.

## Safety and provenance

- The LLM is not a classifier and cannot override model outputs.
- Retrieved passages must retain source metadata.
- Missing structured model, retriever or LLM services are represented explicitly.
- No clinical diagnosis or calibrated clinical probability is claimed.

## Not yet implemented

- FastAPI `/agent/analyze` route.
- Persistent vector database and document ingestion.
- Embedding model setup.
- LLM provider configuration.
- Structured-data model integration.
- End-to-end tests against the real ViT checkpoint and indexed documents.
