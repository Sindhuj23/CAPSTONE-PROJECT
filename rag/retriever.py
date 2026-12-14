from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "storage"
COLLECTION_NAME = "dermnet_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DISEASE_LABELS = {
    "Actinic Keratoses": "akiec",
    "Basal Cell Carcinoma": "bcc",
    "Benign Keratosis": "bkl",
    "Dermatofibroma": "df",
    "Melanoma": "mel",
    "Melanocytic Nevi": "nv",
    "Vascular Lesions": "vasc",
}
COMPARISON_TERMS = (
    "compare",
    "comparison",
    "versus",
    " vs ",
    "difference",
    "differentiate",
    "distinguish",
    "between",
)
def create_retriever(top_k=4):
    """Create a prediction-aware DermNet semantic retriever."""
    print("Loading local embedding model for retrieval...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    if collection.count() == 0:
        raise RuntimeError("The DermNet collection is empty.")
    print(f"Retriever initialized: {collection.count()} documents.")
    def retrieve(query: str, predicted_disease: str | None = None):
        question = query.strip()
        search_query = question
        if predicted_disease:
            search_query = f"{predicted_disease}. {question}"
        if not search_query:
            search_query = "General educational information about skin conditions."
        # Restrict retrieval to the predicted class unless comparison is requested.
        comparison_requested = any(
            term in question.lower() for term in COMPARISON_TERMS
        )
        predicted_label = DISEASE_LABELS.get(predicted_disease)
        filters = None
        if predicted_label and not comparison_requested:
            filters = {"class_label": predicted_label}
        query_embedding = model.encode(
            search_query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, collection.count()),
            where=filters,
            include=["documents", "metadatas", "distances"],
        )
        passages = []
        for text, metadata in zip(
            results["documents"][0],
            results["metadatas"][0],
        ):
            passages.append({
                "text": text,
                "source": {
                    "title": metadata["title"],
                    "publisher": metadata["publisher"],
                    "url": metadata["url"],
                    "retrieved_at": metadata["retrieved_at"],
                },
            })
        return passages
    return retrieve
if __name__ == "__main__":
    retriever = create_retriever(top_k=4)
    test_queries = [
        ("Explain the features and treatment of melanoma.", "Melanoma"),
        ("Explain the characteristics of moles.", "Melanocytic Nevi"),
        ("What is basal cell carcinoma?", "Basal Cell Carcinoma"),
        (
            "Compare melanocytic nevi and melanoma.",
            "Melanocytic Nevi",
        ),
    ]
    for question, disease in test_queries:
        print("\n" + "=" * 65)
        print("QUESTION:", question)
        print("PREDICTED CLASS:", disease)
        passages = retriever(question, disease)
        for index, passage in enumerate(passages, start=1):
            print(f"\nResult {index}")
            print("Source:", passage["source"]["title"])
            print("URL:", passage["source"]["url"])
            print("Text:", passage["text"][:350])
