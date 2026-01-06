# THE NEW AND IMPROVED STEP 1: PREPARE AND MERGE YOUR DATA

import pandas as pd
import ast # This library helps us safely evaluate the string-formatted lists in the CSV

# --- 1. Load Both Datasets ---
df_movies = pd.read_csv("tmdb_5000_movies.csv")
df_credits = pd.read_csv("tmdb_5000_credits.csv")

# --- 2. Merge the Datasets ---
# We merge on the 'id' column from df_movies and the 'movie_id' column from df_credits
# The column 'title' in df_credits is a duplicate, so we'll use the one from df_movies
df_merged = df_movies.merge(df_credits, left_on='id', right_on='movie_id')

# --- 3. Clean and Extract Key Information ---
# The 'genres', 'cast', and 'crew' columns are strings that look like lists of dictionaries.
# We need to write small helper functions to pull out the information we want.

# Function to get the name from a list of dictionaries (like genres)
def get_names(text_list):
    try:
        names = [item['name'] for item in ast.literal_eval(text_list)]
        return ", ".join(names)
    except:
        return ""

# Function to get the director's name from the crew list
def get_director(text_list):
    try:
        for item in ast.literal_eval(text_list):
            if item['job'] == 'Director':
                return item['name']
        return ""
    except:
        return ""

# Function to get the top 3 actors from the cast list
def get_main_actors(text_list):
    try:
        names = [item['name'] for item in ast.literal_eval(text_list)]
        return ", ".join(names[:3]) # Get the first 3 actors
    except:
        return ""

# Apply these functions to create new, clean columns
df_merged['genres_clean'] = df_merged['genres'].apply(get_names)
df_merged['director'] = df_merged['crew'].apply(get_director)
df_merged['actors'] = df_merged['cast'].apply(get_main_actors)

# --- 4. Create the Final DataFrame ---
# We select only the columns we will actually use for our search index
df_final = df_merged[[
    'id',
    'title_x', # Use the title from the original movies file
    'overview',
    'genres_clean',
    'director',
    'actors'
]].copy()

# Rename 'title_x' to 'title' for simplicity
df_final.rename(columns={'title_x': 'title'}, inplace=True)

# Remove movies with no overview
df_final.dropna(subset=['overview'], inplace=True)

# Finally, for our example, let's just use the first 100 movies
df_sample = df_final.head(100).copy()
print(df_sample['overview'][0])

# Add this at the VERY END of your merge.py file

# Save the final, clean DataFrame to a new CSV file.
df_sample.to_csv('tmdb_movies_cleaned.csv', index=False)

print("\nSuccessfully created 'tmdb_movies_cleaned.csv' with the prepared data!")