<div align="center">

# 📰 News Category Classifier

**Classify any news headline into 1 of 10 categories in milliseconds, using TF-IDF + Linear SVM, served through a Streamlit web app.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-79.3%25-2ea44f?style=for-the-badge)

<!-- After deploying on Streamlit Community Cloud, uncomment and paste your app URL:
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP.streamlit.app)
-->

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Demo](#-demo)
- [Dataset](#-dataset)
- [How It Works](#️-how-it-works)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Limitations & Future Work](#-limitations--future-work)
- [Author](#-author)

---

## 🔍 Overview

News platforms publish thousands of articles every day, and tagging each one by hand is slow and inconsistent. This project builds an **NLP text-classification pipeline** that reads a headline and predicts its category automatically.

**Highlights**

- 🧹 **Text preprocessing:** lowercasing, symbol removal and whitespace normalisation
- 🔤 **TF-IDF features:** unigrams + bigrams, English stop-words removed (~176K features)
- ⚡ **Linear SVM classifier:** fast to train, strong on high-dimensional sparse text
- 📊 **Full evaluation:** classification report and confusion-matrix heatmap
- 🌐 **Streamlit web app:** type a headline or pick an example and get an instant prediction
- 💾 **Ready-to-use artifacts:** the trained model and vectorizer are saved with `joblib`, so you can run the app without retraining

---

## 🎬 Demo

<!-- Add a screenshot of the running app: save it as assets/app_screenshot.png and uncomment -->
<!-- <p align="center"><img src="assets/app_screenshot.png" width="700" alt="App screenshot"/></p> -->

| Input headline | Predicted category |
| :--- | :--- |
| *India defeats South Africa to win T20 World Cup 2024* | `SPORTS` |
| *Stock markets surge as RBI holds interest rates steady* | `BUSINESS` |
| *Top 10 beaches to visit in Goa this winter* | `TRAVEL` |
| *How to talk to your toddler about screen time* | `PARENTING` |
| *WHO warns about new COVID-19 subvariant* | `WORLD NEWS` |

> The app also includes a dropdown of example headlines, so you can try it with one click.

---

## 📂 Dataset

| Property | Value |
| :--- | :--- |
| File | `NewsCategorizer.csv` |
| Source | HuffPost news articles |
| Raw rows | 50,000 |
| Rows after cleaning | 47,332 (rows with missing values dropped) |
| Columns | `category`, `headline`, `links`, `short_description`, `keywords` |
| Feature used | `headline` (avg. ~9 words) |
| Target | `category` (10 classes) |

**Categories:** `BUSINESS` · `ENTERTAINMENT` · `FOOD & DRINK` · `PARENTING` · `POLITICS` · `SPORTS` · `STYLE & BEAUTY` · `TRAVEL` · `WELLNESS` · `WORLD NEWS`

The dataset is **well balanced**, with roughly 4,500–4,900 articles per class, so accuracy is a fair metric here.

<p align="center">
  <img src="assets/category_distribution.png" width="420" alt="Category distribution"/>
</p>

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A[📰 Raw headline] --> B[🧹 Clean text<br/>lowercase · strip symbols · trim spaces]
    B --> C[🔤 TF-IDF Vectorizer<br/>1–2 grams · stop-words removed]
    C --> D[⚡ Linear SVM]
    D --> E[🏷️ Predicted category]
```

| Step | Details |
| :--- | :--- |
| **1. Preprocessing** | Lowercase → remove everything except `a–z` and spaces → collapse extra whitespace |
| **2. Split** | 80 / 20 stratified train–test split (`random_state=42`) → 37,865 train / 9,467 test |
| **3. Vectorization** | `TfidfVectorizer(ngram_range=(1, 2), stop_words='english', max_df=0.7)` |
| **4. Model** | `LinearSVC()` from scikit-learn |
| **5. Persistence** | `svm_model.pkl` and `vectorizer.pkl` saved with `joblib` |

The Streamlit app runs the **exact same cleaning steps** before vectorizing your input, so predictions match what the model saw during training.

---

## 📈 Results

**Overall accuracy: 79.3%** on 9,467 unseen headlines (macro F1 = 0.79).

| Category | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: |
| 🏆 SPORTS | 0.88 | 0.96 | **0.92** |
| STYLE & BEAUTY | 0.84 | 0.87 | 0.85 |
| FOOD & DRINK | 0.83 | 0.85 | 0.84 |
| BUSINESS | 0.80 | 0.83 | 0.81 |
| WORLD NEWS | 0.77 | 0.81 | 0.79 |
| ENTERTAINMENT | 0.80 | 0.77 | 0.78 |
| TRAVEL | 0.80 | 0.74 | 0.77 |
| POLITICS | 0.79 | 0.71 | 0.75 |
| PARENTING | 0.74 | 0.71 | 0.72 |
| WELLNESS | 0.67 | 0.69 | 0.68 |
| **Macro avg** | **0.79** | **0.79** | **0.79** |

<p align="center">
  <img src="assets/confusion_matrix.png" width="650" alt="Confusion matrix"/>
</p>

### 💡 Key Insights

- **Sports is the easiest class** (96% recall). Its vocabulary (team names, *win*, *match*, *cup*) is very distinctive.
- **Politics ↔ World News** is the biggest confusion: 107 political headlines were tagged as World News. International politics naturally belongs to both.
- **Parenting → Wellness** (95 errors) and **Wellness** overall score lowest, because health, family and lifestyle headlines share a lot of words.
- These mistakes are mostly **semantically reasonable**. They point to overlapping categories rather than a weak model.

---

## 🗂️ Project Structure

```
News-Category_Classification/
├── app.py                              # Streamlit web app
├── News_Categorizer_Predictor.ipynb    # EDA, preprocessing, training & evaluation
├── NewsCategorizer.csv                 # Dataset (50K HuffPost headlines)
├── svm_model.pkl                       # Trained LinearSVC model
├── vectorizer.pkl                      # Fitted TF-IDF vectorizer
├── requirements.txt                    # Python dependencies
├── assets/                             # Charts used in this README
│   ├── category_distribution.png
│   └── confusion_matrix.png
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.9+**
- `pip`

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Praty02/News-Category_Classification.git
cd News-Category_Classification

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🖥️ Usage

### Run the web app

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser, type or pick a headline, and click **🚀 Classify**.

### Use the model in Python

```python
import re
import joblib

model = joblib.load("svm_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict_category(text: str) -> str:
    cleaned = re.sub(r"[^a-z\s]", "", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return model.predict(vectorizer.transform([cleaned]))[0]

print(predict_category("Top 10 beaches to visit in Goa this winter"))  # → TRAVEL
```

### Retrain the model

Open `News_Categorizer_Predictor.ipynb` in Jupyter / VS Code and run all cells. The last cell overwrites `svm_model.pkl` and `vectorizer.pkl` with the newly trained versions.

---

## 🔮 Limitations & Future Work

**Current limitations**
- Uses **headlines only**. Short text gives limited context, especially for overlapping topics.
- Covers **10 categories**. Headlines from other topics are forced into the closest one. For example, *"Apple announces iPhone 16 with AI features"* is predicted as `FOOD & DRINK`, because there is no Tech class and the model only knows "apple" as a fruit.
- A bag-of-words model has **no real understanding of context** (word sense, named entities).
- No confidence score is shown with predictions.

**Planned improvements**
- [ ] Add categories such as **Tech** and **Science**
- [ ] Combine `headline` + `short_description` for richer input
- [ ] Show the top-3 predictions with confidence scores
- [ ] Compare with Logistic Regression, Naive Bayes and fine-tuned **DistilBERT**
- [ ] Hyperparameter tuning with `GridSearchCV`
- [ ] Deploy publicly on **Streamlit Community Cloud**

---

## 👤 Author

**Pratyush Sharma**, aspiring Data Analyst

[![GitHub](https://img.shields.io/badge/GitHub-Praty02-181717?style=flat-square&logo=github)](https://github.com/Praty02)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-pratyushh0208-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/pratyushh0208)
[![Email](https://img.shields.io/badge/Email-pratyushh0208%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:pratyushh0208@gmail.com)

<div align="center">

⭐ **If you found this project useful, consider giving it a star!**

</div>
