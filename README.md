# SDG-Classifier: Multi-model Text Classification for Sustainable Development Goals

This project implements a comprehensive Machine Learning pipeline to classify textual data into the 16 **Sustainable Development Goals (SDG)** using the **OSDG Community Dataset (2024)**. As a 22-year-old Systems Engineering student at Universidad de los Andes, I developed this project to demonstrate a full ML lifecycle—from handling severe class imbalance to simulating deployment.

## 1. Main Objectives

1. **Large Scale Processing:** Prepare and vectorize the OSDG dataset (43,000+ records).
2. **Model Benchmarking:** Compare four distinct algorithmic families.
3. **Imbalance Mitigation:** Use **LLMs** (Large Language Models) to generate synthetic data for minority classes.
4. **Production Engineering:** Build a robust Scikit-Learn pipeline for end-to-end inference.

## 2. Installation & Requirements

### Requirements

- Python 3.9+
- `scikit-learn`: For modeling and vectorization.
- `pandas` & `numpy`: For data manipulation.
- `matplotlib` & `seaborn`: For performance visualization.
- `joblib`: For model serialization.

```bash
pip install -r requirements.txt

```

## 3. Methodology & Technical Stack

### Methodology

- **Stratified Splitting:** 80/20 train-test split ensuring class proportions are maintained.
- **Feature Engineering:** TF-IDF vectorization with unigrams and bigrams, limited to 30,000 features to balance semantic richness and computational efficiency.
- **Hyperparameter Tuning:** Systematic search via `GridSearchCV` using 5-fold cross-validation.

### Technical Stack

- **Models:** Multinomial Naive Bayes, Logistic Regression, LinearSVC, and Random Forest.
- **Metrics:** F1-Macro Score (primary due to imbalance), Micro-average Precision-Recall, and AUC-ROC curves.

## 4. Initial Results & Evaluation

The **LinearSVC** model emerged as the winner for production deployment.

| Model               | Accuracy   | F1-Macro   | Micro-AP   | AUC (Macro) | AUC (Micro) |
| ------------------- | ---------- | ---------- | ---------- | ----------- | ----------- |
| **LinearSVC**       | **0.7375** | **0.7127** | 0.7472     | 0.9354      | 0.9439      |
| Logistic Regression | 0.7340     | 0.7086     | **0.7753** | **0.9469**  | **0.9544**  |
| Random Forest       | 0.6748     | 0.6455     | 0.7124     | 0.9327      | 0.9424      |
| Naive Bayes         | 0.6469     | 0.5815     | 0.7087     | 0.9369      | 0.9342      |

### Evaluation Insights

- **LinearSVC:** Demonstrated the best balance across all 16 SDGs by maximizing margins in high-dimensional space.
- **Logistic Regression:** Showed superior probability calibration, as evidenced by its leading Micro-average Precision-Recall score.
- **Imbalance Handling:** The use of `class_weight='balanced'` was critical in achieving a high F1-Macro score despite the dominance of SDG 16.

## 5. Usage of AI

AI was used to improve existing functions and quality of graphs, as well as to generate synthetic data to address the class imbalance.

A key component of this project will be addressing the **class imbalance**. I will utilize **LLMs** to generate high-quality synthetic text samples for underrepresented SDGs. This data augmentation strategy will contribute to increasing the F1-score for minority classes, ensuring the model is fair and robust across all goals.

## 6. Conclusions & Future Work

### Conclusions

- Linear models (SVC and Logistic Regression) outperform non-linear ones like Random Forest in high-dimensional, sparse TF-IDF spaces.
- Strategic feature selection (max 30,000 features) prevents overfitting while maintaining semantic nuances.

### Future Work

- **Data Augmentation:** Using LLMs to generate synthetic data to address the class imbalance.
- **Deployment:** Implementation of a REST API using FastAPI.
- **Deep Learning:** Experimenting with Transformers (BERT/RoBERTa) to capture deeper linguistic contexts.
- **Monitoring:** Creating a dashboard to monitor prediction drift over time.

## 7. Final Pipeline & Usage

The final model is encapsulated in a Scikit-Learn `Pipeline` for seamless inference.

```python
import joblib

# Load the winning pipeline
pipeline = joblib.load('models/lsvc_sdg_pipeline.joblib')

# Predict a new text
text = ["Access to clean water is a fundamental human right."]
prediction = pipeline.predict(text)
print(f"Predicted SDG: {prediction[0]}")

```
