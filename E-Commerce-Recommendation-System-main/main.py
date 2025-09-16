from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import traceback
import os

# ---- Import your models ----
# Note: Corrected class names to match the model files
from models.tfidf_model import TfidfRecommender
from models.word2vec_model import Word2VecRecommender
from models.lstm_model import LSTMRecommender
from models.hybrid_bert import HybridBertRecommender
from models.ner_model import NERRecommender

# ---- Flask setup ----
app = Flask(__name__, template_folder='frontend', static_folder='frontend')
CORS(app)

# ---- Load dataset ----
DATA_PATH = "data/amazon.csv" # Make sure this path is correct
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please add your dataset file.")
df = pd.read_csv(DATA_PATH)

# ---- Initialize all models once ----
print("Initializing models...")
models = {
    "tfidf": TfidfRecommender(df),
    "word2vec": Word2VecRecommender(df),
    "bert": HybridBertRecommender(df),
    "ner": NERRecommender(df),
    "lstm": LSTMRecommender(df), # This model takes longer to train
}

# ---- Fit each model ----
for name, model in models.items():
    try:
        print(f"Fitting {name} model...")
        model.fit()
        print(f"{name} model ready ✅")
    except Exception as e:
        print(f"⚠️ Error fitting {name} model: {e}")
        traceback.print_exc()

@app.route('/')
def home():
    # Serves the index.html file
    return render_template('index.html')

@app.route('/recommend', methods=['GET'])
def recommend_api():
    model_key = request.args.get('model')
    query = request.args.get('query')

    if not model_key or model_key not in models:
        return jsonify({'error': 'Invalid or missing `model` parameter'}), 400

    if not query:
        return jsonify({'error': 'Missing `query` parameter'}), 400

    try:
        # Call the recommend method which is standardized across all models
        results = models[model_key].recommend(query)
        
        # Ensure results are in a JSON-serializable format (list of dicts or list of strings)
        if isinstance(results, pd.DataFrame):
            response_data = results.to_dict(orient='records')
        elif isinstance(results, (list, dict, str)):
            response_data = results
        else:
            response_data = str(results)
            
        return jsonify({
            'model': model_key,
            'query': query,
            'results': response_data
        })
    except Exception as e:
        print("Error during recommendation:", traceback.format_exc())
        return jsonify({'error': f"An internal error occurred: {e}"}), 500

if __name__ == '__main__':
    # Spacy model download command
    try:
        import spacy
        spacy.load('en_core_web_sm')
    except OSError:
        print('Downloading spacy model en_core_web_sm...')
        os.system('python -m spacy download en_core_web_sm')
        
    app.run(port=5000, debug=True)