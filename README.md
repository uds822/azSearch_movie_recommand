# Azure AI Movie Recommender

A semantic movie recommendation system built using **Azure AI Search** and **Azure OpenAI**. This project demonstrates how to use vector embeddings to find similar content based on natural language descriptions.

## Features
* **Vector Search:** Uses Azure OpenAI `text-embedding-3-small` to generate 1536-dimension embeddings.
* **Hybrid Search Ready:** Built on Azure AI Search with HNSW (Hierarchical Navigable Small World) algorithm for fast similarity retrieval.
* **Data Engineering:** Includes scripts for cleaning TMDB datasets and merging movie/credit metadata.

## Tech Stack
* Python (Pandas, Requests)
* Azure OpenAI Service
* Azure AI Search
* Dotenv for secure configuration
