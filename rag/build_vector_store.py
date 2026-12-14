import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "dermnet_documents.jsonl"
DB_DIR = BASE_DIR / "storage"
COLLECTION_NAME = "dermnet_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 16
def load_documents():
    with DATA_FILE.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
def main():
    documents = load_documents()
    if not documents:
        raise RuntimeError("No documents found.")
    print(f"Loaded {len(documents)} document chunks.")
    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    # Rebuild this dedicated collection to prevent stale chunks.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start:start + BATCH_SIZE]
        texts = [doc["text"] for doc in batch]
        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        collection.add(
            ids=[doc["id"] for doc in batch],
            documents=texts,
            metadatas=[doc["metadata"] for doc in batch],
            embeddings=embeddings.tolist(),
        )
        print(
            f"Stored {min(start + len(batch), len(documents))}"
            f"/{len(documents)} chunks"
        )
    print("\nVector database created successfully.")
    print("Collection:", COLLECTION_NAME)
    print("Stored documents:", collection.count())
    print("Database location:", DB_DIR)
if __name__ == "__main__":
    main()
