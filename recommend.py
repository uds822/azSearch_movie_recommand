import os
import json
import requests
from typing import Optional, List
from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient

load_dotenv()

# --- Azure AI Search config ---
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT") # e.g., https://<service>.search.windows.net
AZURE_SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY")
INDEX_NAME = "movies-index"

# --- Azure OpenAI Embeddings config ---
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT") # e.g., https://<openai-resource>.openai.azure.com/
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

EMBEDDING_DIM = 1536 # must match your index's vector_search_dimensions

search_client = SearchClient(
    endpoint=AZURE_SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=AzureKeyCredential(AZURE_SEARCH_KEY)
)

def _get_movie_doc_by_title(title: str) -> Optional[dict]:
    """
    Fetch the first document by title (only retrievable fields: id, title, overview).
    """
    results = search_client.search(
        search_text=title,
        search_fields=["title"],
        select=["id", "title", "overview"],
        top=1
    )
    for doc in results:
        return doc
    return None

def _embed_text_azure_openai(text: str) -> Optional[List[float]]:
    """
    Create an embedding using Azure OpenAI Embeddings (REST).
    """
    if not text:
        return None
    
    url = f"{AZURE_OPENAI_ENDPOINT}/openai/deployments/{AZURE_OPENAI_EMBEDDING_DEPLOYMENT}/embeddings?api-version=2024-02-01"
    headers = {
        "Content-Type": "application/json",
        "api-key": AZURE_OPENAI_API_KEY,
    }
    payload = {"input": text}

    resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=30)
    resp.raise_for_status()
    data = resp.json()

    emb = data.get("data", [{}])[0].get("embedding")
    if not emb or not isinstance(emb, list):
        return None
    
    if EMBEDDING_DIM and len(emb) != EMBEDDING_DIM:
        # Optional: warn mismatch
        print(f"Warning: embedding length {len(emb)} != expected {EMBEDDING_DIM}")
    
    return [float(x) for x in emb]

def recommend_similar_movies(movie_title: str, top_k: int = 5):
    # # 1) Find the seed movie (get its overview text)
    doc = _get_movie_doc_by_title(movie_title)
    if not doc:
        print(f"Movie '{movie_title}' not found in Azure AI Search.")
        return

    seed_id = doc.get("id")
    seed_title = doc.get("title")
    seed_overview = doc.get("overview")

    if not seed_overview:
        print(f"Movie '{movie_title}' found but missing overview text to embed.")
        return

    # # 2) Compute the query vector via Azure OpenAI embeddings
    query_vector = _embed_text_azure_openai(seed_overview)
    if not query_vector:
        print("Failed to compute embedding for the overview.")
        return

    # # 3) Vector similarity search (SDK 11.7.0b1: use vector_queries with 'vector' key)
    results = search_client.search(
        search_text=None,
        vector_queries=[{
            "kind": "vector",
            "fields": "overview_vector",
            "k": top_k + 1, # +1 so we can skip the seed item
            "vector": query_vector
        }],
        select=["id", "title", "overview"]
    )

    # # 4) Print top-K (skip the same movie if it appears)
    print(f"\nTop {top_k} recommendations similar to '{movie_title}':")
    shown = 0
    for r in results:
        rid = r.get("id")
        rtitle = r.get("title")
        if rid == seed_id or (rtitle and seed_title and rtitle.lower() == seed_title.lower()):
            continue
        
        print(f"- {rtitle}")
        shown += 1
        if shown >= top_k:
            break

if __name__ == "__main__":
    movie_title = input("Enter a movie title: ").strip()
    recommend_similar_movies(movie_title)