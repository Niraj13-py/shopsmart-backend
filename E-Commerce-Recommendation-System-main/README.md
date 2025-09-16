# E-Commerce Recommendation System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python) ![Flask](https://img.shields.io/badge/Flask-2.2-000000?style=for-the-badge&logo=flask) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-FF6F00?style=for-the-badge&logo=tensorflow) ![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?style=for-the-badge&logo=scikit-learn)

## Abstract

This project is a multi-modal recommendation engine that implements and benchmarks five distinct NLP and deep learning models for e-commerce product suggestions. The system is architected as a full-stack application with a Python/Flask backend serving the model inference API and a lightweight HTML/JS frontend for user interaction.

### System Architecture

The application follows a decoupled client-server architecture:

`Frontend (HTML/JS) ==> Flask API Endpoint ==> Model Inference Engine ==> JSON Response`

---

## Dataset and Performance

**Important:** The performance and quality of the recommendations are entirely dependent on the **`amazon.csv`** dataset provided in this repository. All models are trained exclusively on this data.

The system will perform significantly better with a larger, cleaner, and more diverse dataset containing a wider variety of products. As shown in the showcase, the models correctly report when an item is not found in the dataset.

---

## Model Methodology

The core of this project is the implementation of five different models, each leveraging a unique approach to generate recommendations or predictions.

### TF-IDF Hybrid Model
* **Technique:** Lexical matching using Term Frequency-Inverse Document Frequency combined with numerical features.
* **Mechanism:** Generates a sparse matrix of TF-IDF scores from product text. Recommendations are based on the highest cosine similarity between product vectors.

### Word2Vec (Skip-Gram) Model
* **Technique:** Semantic similarity using pre-trained word embeddings.
* **Mechanism:** Product descriptions are converted into dense vector embeddings by averaging the Word2Vec vectors of their constituent words to capture contextual relationships.

### Sentence-BERT (SBERT) Model
* **Technique:** Deep contextual semantic similarity using a transformer architecture.
* **Mechanism:** Employs a Siamese network structure to generate sentence-level embeddings that capture nuanced semantic meaning for the most contextually aware recommendations.

### NER Hybrid Model
* **Technique:** Entity-based filtering and recommendation.
* **Mechanism:** Utilizes SpaCy for Named Entity Recognition (NER) to extract key entities (brands, products) and create a hybrid feature vector for finding products with similar key attributes.

### LSTM Rating Predictor
* **Technique:** A regression model using a Recurrent Neural Network (RNN).
* **Mechanism:** Instead of recommending, this model processes product text as sequential data to predict a continuous value—the product's likely rating.

---

## Application Showcase

### Main Interface
The UI allows for easy selection of any of the five models and real-time querying.

![Main Page](./screenshots/main_page.png)

### SBERT (BERT) Model in Action
Demonstrating highly relevant semantic search results for the query "charger".

![BERT Prediction](./screenshots/bert_prediction.png)

### LSTM Rating Prediction
The LSTM predicts a star rating for a "Type C Cable" based on its descriptive text.

![LSTM Predictions](./screenshots/LSTM_predictions.png)

### TF-IDF Model Results
The TF-IDF model effectively finds products with matching keywords in their descriptions.

![TFIDF Results](./screenshots/TFIDF_results.png)

### Word2Vec Model Results
Semantic search using Word2Vec, showing recommendations based on conceptual similarity.

![Word2Vec Results](./screenshots/Word2Vec_results.png)
### Handling Searches for Items Not in the Dataset
The system gracefully informs the user when no relevant products are found because they are not in the dataset (e.g., searching for "lighter").


### NER Model Results
Recommendations from the NER model, focusing on identified entities.

![NER Results](./screenshots/ner_results.png)

---

## Local Deployment

To run this project locally, follow these steps:

1.  **Clone the repository:**
    ```sh
    git clone [https://github.com/mohitrock850/E-Commerce-Recommendation-System.git](https://github.com/mohitrock850/E-Commerce-Recommendation-System.git)
    cd E-Commerce-Recommendation-System
    ```

2.  **Create and activate a virtual environment:**
    ```sh
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```sh
    pip install -r requirements.txt
    ```

4.  **Run the application:**
    ```sh
    python main.py
    ```
    The server will start at `http://127.0.0.1:5000`.

---

## Future Work

* **Containerization:** Dockerize the application for consistent deployment environments.
* **Database Integration:** Replace the static `amazon.csv` with a proper database (e.g., PostgreSQL) for scalability.
* **Collaborative Filtering:** Implement a user-based or item-based collaborative filtering model to add personalized recommendations.
* **Cloud Deployment:** Deploy the application to a cloud service like AWS or Heroku.

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
