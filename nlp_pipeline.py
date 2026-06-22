import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

print("=" * 60)
print("COMPLETE NLP PIPELINE - TEXT CLASSIFICATION")
print("=" * 60)
print()

np.random.seed(42)

data = [
    ("I absolutely love this product! It's amazing and works perfectly.", "positive"),
    ("Great service and fast shipping! Highly recommend.", "positive"),
    ("Amazing quality! I'm very satisfied with my purchase.", "positive"),
    ("Good value for the price. Very happy with it.", "positive"),
    ("The customer support was very helpful and friendly.", "positive"),
    ("Excellent product! Will definitely buy again.", "positive"),
    ("Fantastic! Exceeded all my expectations.", "positive"),
    ("Works well. Happy with the purchase.", "positive"),
    ("Best product ever! I'm so happy with it.", "positive"),
    ("Really impressed with the quality and design.", "positive"),
    ("This is the worst thing I have ever bought. Completely useless.", "negative"),
    ("Not worth the money. Very disappointed with the quality.", "negative"),
    ("Terrible experience. Will never buy from them again.", "negative"),
    ("I hate this. It broke in one day of use.", "negative"),
    ("Waste of money. Completely useless product.", "negative"),
    ("Horrible quality. Avoid buying this product.", "negative"),
    ("I don't like it. Not what I expected at all.", "negative"),
    ("Very poor quality. Extremely disappointed.", "negative"),
    ("Worst purchase ever. I completely regret it.", "negative"),
    ("The product is faulty and completely useless.", "negative"),
    ("The product works fine. Nothing special.", "neutral"),
    ("This is okay. Not great, not bad.", "neutral"),
    ("It's decent for the price. No complaints.", "neutral"),
    ("Average product. Does what it says but nothing more.", "neutral"),
    ("It's neither good nor bad. Just average.", "neutral"),
    ("Decent quality for the price. Satisfactory.", "neutral"),
    ("I'm neutral about this product. It works fine.", "neutral"),
    ("It's fine. Nothing to complain about.", "neutral"),
    ("Does the job but nothing extraordinary.", "neutral"),
    ("It's an average product. Nothing special.", "neutral")
]

df = pd.DataFrame(data, columns=['text', 'sentiment'])
print("[1] Original Dataset:")
print("-" * 40)
print(f"Total Records: {len(df)}")
print(f"Columns: {df.columns.tolist()}")
print(df.head())
print()

class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def tokenize(self, text):
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        return [token for token in tokens if token not in self.stop_words]
    
    def stem_tokens(self, tokens):
        return [self.stemmer.stem(token) for token in tokens]
    
    def lemmatize_tokens(self, tokens):
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text, use_stemming=True, use_lemmatization=False):
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        tokens = self.remove_stopwords(tokens)
        
        if use_stemming:
            tokens = self.stem_tokens(tokens)
        
        if use_lemmatization:
            tokens = self.lemmatize_tokens(tokens)
        
        return ' '.join(tokens)

preprocessor = TextPreprocessor()

df['cleaned_text'] = df['text'].apply(preprocessor.preprocess)
df['tokenized'] = df['cleaned_text'].apply(word_tokenize)

print("[2] After Preprocessing:")
print("-" * 40)
print(df[['text', 'cleaned_text']].head())
print()

print("[3] Tokenization Example:")
print("-" * 40)
sample_text = df['text'].iloc[0]
tokens = word_tokenize(sample_text)
print(f"Original: {sample_text}")
print(f"Tokens: {tokens}")
print()

X = df['cleaned_text']
y = df['sentiment']

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

print("[4] Data Split:")
print("-" * 40)
print(f"Training set: {len(X_train)} samples")
print(f"Testing set: {len(X_test)} samples")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Naive Bayes': MultinomialNB(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='linear', random_state=42)
}

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)

print("\n[5] Training Models with Pipeline:")
print("-" * 40)

results = {}
for name, model in models.items():
    pipeline = Pipeline([
        ('vectorizer', vectorizer),
        ('classifier', model)
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    results[name] = {
        'pipeline': pipeline,
        'accuracy': accuracy,
        'predictions': y_pred
    }
    
    print(f"{name}: {accuracy * 100:.2f}%")

print("\n[6] Best Model:")
best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_accuracy = results[best_model_name]['accuracy'] * 100
print(f"Best Model: {best_model_name} with {best_accuracy:.2f}% accuracy")

print("\n[7] Classification Report (Best Model):")
print("-" * 40)
y_pred_best = results[best_model_name]['predictions']
print(classification_report(y_test, y_pred_best, target_names=label_encoder.classes_))

print("\n[8] Feature Importance (if available):")
print("-" * 40)
best_pipeline = results[best_model_name]['pipeline']
vectorizer_model = best_pipeline.named_steps['vectorizer']

if best_model_name in ['Logistic Regression', 'SVM']:
    classifier = best_pipeline.named_steps['classifier']
    if hasattr(classifier, 'coef_'):
        feature_names = vectorizer_model.get_feature_names_out()
        importance = np.abs(classifier.coef_[0])
        top_indices = np.argsort(importance)[-10:]
        print("Top 10 Important Features:")
        for idx in top_indices:
            print(f"  {feature_names[idx]}: {importance[idx]:.4f}")

elif best_model_name == 'Random Forest':
    classifier = best_pipeline.named_steps['classifier']
    if hasattr(classifier, 'feature_importances_'):
        feature_names = vectorizer_model.get_feature_names_out()
        importance = classifier.feature_importances_
        top_indices = np.argsort(importance)[-10:]
        print("Top 10 Important Features:")
        for idx in top_indices:
            print(f"  {feature_names[idx]}: {importance[idx]:.4f}")

print("\n[9] Pipeline Summary:")
print("-" * 40)
print(f"Pipeline Steps:")
for step_name, step in best_pipeline.named_steps.items():
    print(f"  {step_name}: {type(step).__name__}")

print("\n[10] Sample Predictions:")
print("-" * 40)
sample_texts = [
    "I love this product! It's amazing.",
    "This is terrible. I hate it.",
    "It's okay, nothing special.",
    "Fantastic! Highly recommended.",
    "Poor quality. Very disappointed."
]

for text in sample_texts:
    cleaned = preprocessor.preprocess(text)
    pred = best_pipeline.predict([cleaned])[0]
    pred_label = label_encoder.inverse_transform([pred])[0]
    print(f"Text: '{text}'")
    print(f"Predicted Sentiment: {pred_label}")
    print()

print("=" * 60)
print("NLP PIPELINE READY")
print("=" * 60)

plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
sentiment_counts = df['sentiment'].value_counts()
colors = ['green' if x == 'positive' else 'red' if x == 'negative' else 'gray' for x in sentiment_counts.index]
plt.bar(sentiment_counts.index, sentiment_counts.values, color=colors)
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.title('Sentiment Distribution')

plt.subplot(2, 3, 2)
model_names = list(results.keys())
accuracies = [results[m]['accuracy'] * 100 for m in model_names]
plt.bar(model_names, accuracies, color=['blue', 'orange', 'green', 'red'])
plt.xlabel('Model')
plt.ylabel('Accuracy (%)')
plt.title('Model Comparison')
plt.ylim(0, 100)

plt.subplot(2, 3, 3)
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f'Confusion Matrix - {best_model_name}')

plt.subplot(2, 3, 4)
if best_model_name in ['Logistic Regression', 'SVM']:
    plt.text(0.5, 0.5, f'Best Model\n{best_model_name}\nAccuracy: {best_accuracy:.1f}%', 
             horizontalalignment='center', verticalalignment='center', fontsize=14)
plt.axis('off')
plt.title('Best Model Performance')

plt.subplot(2, 3, 5)
word_counts = df['cleaned_text'].str.split().str.len()
plt.hist(word_counts, bins=20, color='purple', alpha=0.7)
plt.xlabel('Word Count')
plt.ylabel('Frequency')
plt.title('Text Length Distribution')

plt.subplot(2, 3, 6)
preprocessed_length = df['cleaned_text'].str.len()
original_length = df['text'].str.len()
plt.scatter(original_length, preprocessed_length, alpha=0.5)
plt.xlabel('Original Length')
plt.ylabel('Preprocessed Length')
plt.title('Original vs Preprocessed Length')

plt.tight_layout()
plt.show()