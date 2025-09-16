import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import hstack
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- NLTK setup ---
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def lemmatize_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.lower().split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

class TfidfRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df_raw = df.copy()
        self.df = None
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.scaler = StandardScaler(with_mean=False)
        self.nn_model = NearestNeighbors(n_neighbors=6, metric='cosine')
        self.hybrid_matrix = None

    def _preprocess(self):
        df = self.df_raw.dropna(subset=['product_name', 'about_product', 'category']).copy()
        for col in ['about_product', 'category', 'review_title', 'review_content']:
            df[col] = df[col].astype(str).apply(lemmatize_text)

        df['combined_text'] = (
            df['about_product'] + " " +
            df['category'] + " " +
            df['review_title'] + " " +
            df['review_content']
        )
        self.df = df.reset_index(drop=True)

    def fit(self):
        self._preprocess()
        tfidf_embeddings = self.tfidf_vectorizer.fit_transform(self.df['combined_text'])
        
        self.df['rating'] = pd.to_numeric(self.df['rating'], errors='coerce').fillna(0)
        # FIXED: More robust way to handle comma in rating_count
        self.df['rating_count'] = self.df['rating_count'].astype(str).str.replace(',', '', regex=False).fillna('0')
        self.df['rating_count'] = pd.to_numeric(self.df['rating_count'], errors='coerce').fillna(0)
        
        num_scaled = self.scaler.fit_transform(self.df[['rating', 'rating_count']])
        
        self.hybrid_matrix = hstack([tfidf_embeddings, num_scaled]).tocsr()
        self.nn_model.fit(self.hybrid_matrix)

    def recommend(self, product_name: str, n: int = 5):
        if self.df is None:
            return "Model not fitted."
            
        try:
            product_name = product_name.lower().strip()
            self.df['product_name_lower'] = self.df['product_name'].astype(str).str.lower().str.strip()
            matches = self.df[self.df['product_name_lower'].str.contains(product_name, na=False)]

            if matches.empty:
                return f"No product found matching name: {product_name}"

            idx = matches.index[0]
            query_vector = self.hybrid_matrix[idx]
            distances, indices = self.nn_model.kneighbors(query_vector, n_neighbors=n + 1)
            
            similar_products = self.df.iloc[indices[0][1:]][['product_id', 'product_name']].copy()
            similar_products['similarity_score'] = 1 - distances[0][1:]
            
            return similar_products
        except Exception as e:
            return f"Error during similarity lookup: {e}"