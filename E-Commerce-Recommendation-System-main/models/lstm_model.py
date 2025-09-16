import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Concatenate, Dropout
from tensorflow.keras.optimizers import Adam

# CHANGED: Renamed class for consistency
class LSTMRecommender:
    def __init__(self, df: pd.DataFrame, max_vocab=10000, max_len=200):
        self.df_raw = df.copy()
        self.tokenizer = Tokenizer(num_words=max_vocab, oov_token="<OOV>")
        self.max_len = max_len
        self.max_vocab = max_vocab
        self.scaler = MinMaxScaler()
        self.model = None
        self.df = None

    def _clean_text(self, text):
        text = str(text).lower()
        text = re.sub(r'\|', ' ', text)
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return text

    def _preprocess_data(self):
        df = self.df_raw.copy().dropna(subset=['product_name', 'about_product', 'review_content', 'rating']).copy()
        
        df['about_product'] = df['about_product'].apply(self._clean_text)
        df['review_title'] = df['review_title'].apply(self._clean_text)
        df['review_content'] = df['review_content'].apply(self._clean_text)
        df['combined_text'] = df['about_product'] + ' ' + df['review_title'] + ' ' + df['review_content']

        self.tokenizer.fit_on_texts(df['combined_text'])
        
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
        df.dropna(subset=['rating'], inplace=True)
        
        df['discount_percentage'] = df['discount_percentage'].astype(str).str.replace('%', '', regex=False).astype(float) / 100
        df['discount_percentage'] = df['discount_percentage'].fillna(0)
        
        self.df = df # Save processed dataframe
        return df

    def _build_model(self):
        text_input = Input(shape=(self.max_len,))
        embedding = Embedding(input_dim=self.max_vocab, output_dim=64)(text_input)
        lstm = LSTM(32)(embedding)
        num_input = Input(shape=(1,))
        combined = Concatenate()([lstm, num_input])
        dense = Dense(32, activation='relu')(combined)
        dropout = Dropout(0.3)(dense)
        output = Dense(1)(dropout)
        
        model = Model(inputs=[text_input, num_input], outputs=output)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        return model

    # ADDED: A fit method to encapsulate training
    def fit(self):
        processed_df = self._preprocess_data()
        sequences = self.tokenizer.texts_to_sequences(processed_df['combined_text'])
        padded_sequences = pad_sequences(sequences, maxlen=self.max_len, padding='post', truncating='post')
        
        numeric_features = self.scaler.fit_transform(processed_df[['discount_percentage']])
        labels = processed_df['rating'].values

        X_text_train, _, X_num_train, _, y_train, _ = train_test_split(
            padded_sequences, numeric_features, labels, test_size=0.2, random_state=42
        )
        
        self.model = self._build_model()
        print("Training LSTM model... (This can take a few minutes)")
        self.model.fit(
            [X_text_train, X_num_train], y_train,
            batch_size=32,
            epochs=5, # Reduced epochs for faster startup
            validation_split=0.1
        )

    # ADDED: A recommend method that predicts rating
    def recommend(self, query):
        if self.model is None or self.df is None:
            return "LSTM model is not trained yet."
        
        query = query.lower().strip()
        matches = self.df[self.df['product_name'].str.lower().str.contains(query, na=False)]

        if matches.empty:
            return [f"No product found matching: '{query}'"]
        
        product = matches.iloc[0]
        
        # Prepare inputs for prediction
        sequence = self.tokenizer.texts_to_sequences([product['combined_text']])
        padded_sequence = pad_sequences(sequence, maxlen=self.max_len, padding='post', truncating='post')
        numeric_feature = self.scaler.transform([[product['discount_percentage']]])
        
        # Predict
        predicted_rating = self.model.predict([padded_sequence, numeric_feature])[0][0]
        
        # Return a user-friendly list of strings
        return [
            f"Product Found: {product['product_name']}",
            f"Predicted Rating: {predicted_rating:.2f} out of 5"
        ]