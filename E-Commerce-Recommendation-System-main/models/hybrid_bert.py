import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer

# CHANGED: Renamed class for consistency
class HybridBertRecommender:
    def __init__(self, df: pd.DataFrame, bert_model_name='all-MiniLM-L6-v2', n_neighbors=5):
        self.df_raw = df.copy()
        self.bert_model = SentenceTransformer(bert_model_name)
        self.mlb = MultiLabelBinarizer()
        self.n_neighbors = n_neighbors
        self.nn_model = NearestNeighbors(n_neighbors=n_neighbors + 1, metric='cosine')
        self.hybrid_embeddings = None
        self.df = None

    def _clean_price(self, price_str):
        if isinstance(price_str, str):
            price_str = re.sub(r'[^\d.]', '', price_str)
            return float(price_str) if price_str else 0.0
        return float(price_str) if price_str else 0.0

    def _clean_text(self, text):
        if pd.isna(text):
            return ""
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    # CHANGED: Renamed preprocess to fit
    def fit(self):
        df = self.df_raw.copy()
        df.dropna(subset=['product_name', 'about_product'], inplace=True)

        df['discounted_price'] = df['discounted_price'].apply(self._clean_price)
        df['actual_price'] = df['actual_price'].apply(self._clean_price)
        df['discount_percentage'] = df['discount_percentage'].astype(str).str.replace('%', '', regex=False).astype(float)
        df['rating_count'] = df['rating_count'].astype(str).str.replace(',', '', regex=False).fillna('0').astype(float)
        
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
        df.fillna({
            'rating_count': 0,
            'discounted_price': df['actual_price'],
            'discount_percentage': 0
        }, inplace=True)
        
        df['review_content'] = df['review_content'].apply(self._clean_text)
        df['review_title'] = df['review_title'].apply(self._clean_text)
        df['about_product'] = df['about_product'].apply(self._clean_text)
        df['product_name'] = df['product_name'].astype(str).str.lower().str.strip()
        
        df['category_list'] = df['category'].astype(str).str.split('|')
        category_matrix = self.mlb.fit_transform(df['category_list'])
        category_embeddings = TruncatedSVD(n_components=10, random_state=42).fit_transform(category_matrix)

        print("Encoding descriptions with BERT... (This may take a moment)")
        desc_embeddings = self.bert_model.encode(df['about_product'].astype(str).tolist(), show_progress_bar=True)
        
        df['price_norm'] = pd.to_numeric(df['discounted_price'], errors='coerce')
        df['rating_norm'] = pd.to_numeric(df['rating'], errors='coerce')
        valid_idx = df[['price_norm', 'rating_norm']].dropna().index
        
        df = df.loc[valid_idx].copy()
        category_embeddings = category_embeddings[valid_idx]
        desc_embeddings = desc_embeddings[valid_idx]

        numerical_features = df[['price_norm', 'rating_norm']].values
        num_pipeline = make_pipeline(StandardScaler(), TruncatedSVD(n_components=2, random_state=42))
        num_embeddings = num_pipeline.fit_transform(numerical_features)
        
        self.hybrid_embeddings = np.hstack([category_embeddings, desc_embeddings, num_embeddings])
        self.df = df.reset_index(drop=True)
        self.nn_model.fit(self.hybrid_embeddings)

    def recommend(self, product_name, top_n=5):
        if self.df is None or self.hybrid_embeddings is None:
            return "Model not trained. Please run fit first."

        product_name = product_name.lower().strip()
        matches = self.df[self.df['product_name'].str.contains(product_name, na=False)]

        if matches.empty:
            return f"No product found with name like: {product_name}"

        idx = matches.index[0]
        distances, indices = self.nn_model.kneighbors([self.hybrid_embeddings[idx]], n_neighbors=top_n + 1)

        results = self.df.iloc[indices[0][1:]][['product_id', 'product_name', 'category']].copy()
        results['similarity_score'] = 1 - distances[0][1:]
        return results