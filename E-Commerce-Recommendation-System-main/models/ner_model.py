import os
import re
import numpy as np
import pandas as pd
import nltk
import spacy
from gensim.models import Word2Vec
from sklearn.neighbors import NearestNeighbors

# --- Setup ---
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading 'en_core_web_sm' for spacy...")
    os.system('python -m spacy download en_core_web_sm')
    nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r"[^a-zA-Z0-9\s]", ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def extract_entities(text):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]

def get_average_vector(tokens, model, dim=100):
    vectors = [model.wv[token] for token in tokens if token in model.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(dim)

class NERRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df_raw = df.copy()
        self.df = None
        self.w2v_model = None
        self.embedding_matrix = None
        self.nn_model = NearestNeighbors(n_neighbors=6, metric='cosine')

    def _preprocess(self):
        df = self.df_raw.dropna(subset=['product_name', 'about_product']).copy()
        # FIXED: Robustly clean rating_count
        df['rating_count'] = df['rating_count'].astype(str).str.replace(',', '', regex=False).fillna('0').astype(float)

        for col in ['product_name', 'about_product', 'review_title', 'review_content']:
            df[col] = df[col].apply(clean_text)

        df['text_blob'] = (
            df['product_name'] + '. ' +
            df['about_product'] + '. ' +
            df['review_title'] + '. ' +
            df['review_content']
        )
        # Using a basic tokenizer for Word2Vec training
        df['tokens'] = df['text_blob'].fillna('').apply(lambda x: x.lower().split())
        self.df = df

    def _train_embeddings(self):
        sentences = self.df['tokens'].tolist()
        self.w2v_model = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=2, sg=1, workers=-1)
        self.df['embedding'] = self.df['tokens'].apply(lambda x: get_average_vector(x, self.w2v_model))

    def fit(self):
        self._preprocess()
        self._train_embeddings()
        self.embedding_matrix = np.vstack(self.df['embedding'].values)
        self.nn_model.fit(self.embedding_matrix)

    def recommend_by_product_name(self, product_query, n=5):
        if self.df is None:
            return "Model not fitted."
            
        product_query = product_query.lower()
        self.df['product_name_lower'] = self.df['product_name'].astype(str).str.lower()
        matches = self.df[self.df['product_name_lower'].str.contains(product_query, na=False)]

        if matches.empty:
            return f"No product found matching: '{product_query}'"

        selected_index = matches.index[0]
        # Find the position in the processed dataframe
        loc_index = self.df.index.get_loc(selected_index)
        query_vector = self.embedding_matrix[loc_index].reshape(1, -1)
        
        distances, indices = self.nn_model.kneighbors(query_vector, n_neighbors=n + 1)
        
        result_df = self.df.iloc[indices[0][1:]]
        result = result_df[['product_name', 'category']].copy()
        result['similarity_score'] = 1 - distances[0][1:]
        return result

    # ADDED: recommend method for API consistency
    def recommend(self, query, n=5):
        return self.recommend_by_product_name(query, n)