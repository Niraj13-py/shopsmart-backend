import pandas as pd
import numpy as np
import re
import nltk
from gensim.models import Word2Vec
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors

# --- NLTK downloads ---
nltk.download('punkt', quiet=True)

class Word2VecRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df_raw = df.copy()
        self.df = None
        self.model = None
        self.scaler = MinMaxScaler()
        self.nn_model = NearestNeighbors(n_neighbors=6, metric='cosine')
        self.final_embeddings = None

    def _clean_price(self, text):
        if pd.isna(text): return 0.0
        text = re.sub(r'[^\d.]', '', str(text))
        return float(text) if text else 0.0

    def _clean_text(self, text):
        if pd.isna(text): return ""
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.lower().strip()

    def _preprocess(self):
        df = self.df_raw.dropna(subset=['product_name', 'about_product']).copy()
        
        df['discounted_price'] = df['discounted_price'].apply(self._clean_price)
        df['actual_price'] = df['actual_price'].apply(self._clean_price)
        df['discount_percentage'] = df['discount_percentage'].astype(str).str.replace('%', '', regex=False).astype(float)
        
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
        # FIXED: Robustly clean rating_count
        df['rating_count'] = df['rating_count'].astype(str).str.replace(',', '', regex=False).fillna('0').astype(float)
        
        for col in ['about_product', 'review_title', 'review_content', 'product_name']:
            df[col] = df[col].astype(str).apply(self._clean_text)

        df['combined_text'] = (
            df['product_name'] + ' ' + df['about_product'] + ' ' +
            df['review_title'] + ' ' + df['review_content']
        )
        df['tokens'] = df['combined_text'].apply(lambda x: x.split())
        self.df = df.reset_index(drop=True)

    def _train_embeddings(self):
        sentences = self.df['tokens'].tolist()
        self.model = Word2Vec(sentences, vector_size=100, window=5, min_count=2, workers=-1)
        
        def get_avg_vector(tokens, model, dim=100):
            vectors = [model.wv[word] for word in tokens if word in model.wv]
            return np.mean(vectors, axis=0) if vectors else np.zeros(dim)

        self.df['text_embedding'] = self.df['tokens'].apply(lambda x: get_avg_vector(x, self.model))

    def _combine_features(self):
        text_embeddings = np.vstack(self.df['text_embedding'].values)

        numeric_features = self.df[[
            'discounted_price', 'actual_price', 'discount_percentage', 'rating', 'rating_count'
        ]].fillna(0) # <-- ADD .fillna(0) HERE
        
        scaled_numeric = self.scaler.fit_transform(numeric_features)

        self.final_embeddings = np.hstack([text_embeddings, scaled_numeric])
    def fit(self):
        self._preprocess()
        self._train_embeddings()
        self._combine_features()
        self.nn_model.fit(self.final_embeddings)

    # CHANGED: Renamed to recommend for consistency
    def recommend(self, product_name: str, n: int = 5):
        if self.df is None:
            return "Model not fitted."
            
        product_name = product_name.lower().strip()
        matches = self.df[self.df['product_name'].str.contains(product_name, na=False)]

        if matches.empty:
            return f"No product found matching name: {product_name}"

        idx = matches.index[0]
        query_vector = self.final_embeddings[idx].reshape(1, -1)
        
        distances, indices = self.nn_model.kneighbors(query_vector, n_neighbors=n + 1)
        results = self.df.iloc[indices[0][1:]][['product_id', 'product_name', 'category']].copy()
        results['similarity_score'] = 1 - distances[0][1:]
        
        return results