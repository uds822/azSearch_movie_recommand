import os
from dotenv import load_dotenv
load_dotenv()

from azure.core.credentials import AzureKeyCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    HnswParameters,
    VectorSearchProfile,
)

AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY")
INDEX_NAME = "movies-index"

credential = AzureKeyCredential(AZURE_SEARCH_KEY)
index_client = SearchIndexClient(endpoint=AZURE_SEARCH_ENDPOINT, credential=credential)

fields = [
    SimpleField(name="id", type=SearchFieldDataType.String, key=True, retrievable=True),
    SearchableField(
        name="title",
        type=SearchFieldDataType.String,
        retrievable=True,
        filterable=True,
        sortable=True,
        facetable=True,
        analyzer_name="standard.lucene"
    ),
    SearchableField(
        name="overview",
        type=SearchFieldDataType.String,
        retrievable=True,
        analyzer_name="standard.lucene"
    ),
    SearchField(
        name="overview_vector",
        type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
        searchable=True,
        vector_search_dimensions=1536,
        vector_search_profile_name="my-hnsw-profile"
    ),
]

hnsw = HnswAlgorithmConfiguration(
    name="HNSW",
    parameters=HnswParameters(m=4, ef_construction=400, ef_search=500, metric="cosine"),
)

vector_search = VectorSearch(
    algorithms=[hnsw],
    profiles=[VectorSearchProfile(name="my-hnsw-profile", algorithm_configuration_name="HNSW")],
)

index = SearchIndex(name=INDEX_NAME, fields=fields, vector_search=vector_search)
index_client.create_or_update_index(index)
print(f"Index '{INDEX_NAME}' created successfully!")

from azure.search.documents import SearchClient
import pandas as pd

df_sample = pd.read_pickle("movies_with_embeddings.pkl")
search_client = SearchClient(endpoint=AZURE_SEARCH_ENDPOINT, index_name=INDEX_NAME, credential=credential)

documents = []
for idx, row in df_sample.iterrows():
    documents.append({
        "id": str(idx),
        "title": row["title"],
        "overview": row["overview"],
        "overview_vector": row["overview_vector"]
    })

print("Uploading documents to Azure AI Search...")
result = search_client.upload_documents(documents=documents)
print(f"Uploaded {len(result)} documents successfully!")