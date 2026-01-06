import os
from dotenv import load_dotenv
from openai import AzureOpenAI
import pandas as pd

# --- Load credentials from .env file ---
load_dotenv()

# --- Configuration ---
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

# --- Initialize the Azure OpenAI client ---
client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version="2023-05-15",
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

# --- Function to Generate Embedding ---
def generate_embedding(text):
    response = client.embeddings.create(
        input=text, 
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT
    )
    return response.data[0].embedding

# --- 1. Load the PREPARED data from the new file ---
df_sample = pd.read_csv('tmdb_movies_cleaned.csv')

# --- Ensure overview is a clean string (avoid NaNs/None) ---
df_sample['overview'] = df_sample['overview'].fillna('').astype(str)

# --- 2. Generate embedding for each movie overview ---
print("Generating embeddings for each movie overview... (This might take a minute)")
df_sample['overview_vector'] = df_sample['overview'].apply(generate_embedding)

# --- Save for the next step ---
df_sample.to_pickle("movies_with_embeddings.pkl")