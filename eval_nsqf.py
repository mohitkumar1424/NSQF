import joblib
import pandas as pd
import re
import string
import sys
from nltk.corpus import stopwords
from sklearn.metrics import classification_report, confusion_matrix

# helper clean_text same as app.py
try:
    stop_words = set(stopwords.words('english'))
except Exception as e:
    stop_words = set(['the','and','is','in','to','of'])

import nltk

def clean_text(text):
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

MODEL_PATH = r"c:\Users\User\Desktop\NSQF\nsqf_classifier.pkl"
VEC_PATH = r"c:\Users\User\Desktop\NSQF\tfidf_vectorizer.pkl"
CSV_PATH = r"C:\Users\User\Desktop\View List of QPs26_09_2025 (1).csv"

print('Loading model and vectorizer...')
model = joblib.load(MODEL_PATH)
vec = joblib.load(VEC_PATH)

print('Loading CSV...')
df = pd.read_csv(CSV_PATH)
print('CSV shape:', df.shape)

if 'NSQF Level' not in df.columns:
    print("No 'NSQF Level' column found; aborting.")
    sys.exit(1)

# Build a richer text field by concatenating all object columns except NSQF Level
obj_cols = [c for c in df.columns if df[c].dtype == 'object' and c != 'NSQF Level']
print('Using object columns for text concat (first 10):', obj_cols[:10])
if not obj_cols:
    # fallback to first column
    text_col = df.columns[0]
    df['_text'] = df[text_col].fillna('').astype(str)
else:
    df['_text'] = df[obj_cols].fillna('').agg(' '.join, axis=1)

# clean
df['_cleaned'] = df['_text'].apply(clean_text)

# Drop missing true labels
df = df[df['NSQF Level'].notnull()].copy()

# ASSUMPTION: convert fractional NSQF levels to nearest integer for classifier evaluation
print('Original NSQF Level dtype:', df['NSQF Level'].dtype)
try:
    y_true = df['NSQF Level'].astype(float).round().astype(int)
except Exception as e:
    print('Error converting NSQF Level to numeric:', e)
    y_true = pd.Categorical(df['NSQF Level']).codes

print('True label distribution (after rounding):')
print(y_true.value_counts().sort_index())

# Predict
X = vec.transform(df['_cleaned'].astype(str).tolist())
print('Transformed X shape:', X.shape)

try:
    y_pred = model.predict(X)
except Exception as e:
    print('Prediction error:', e)
    sys.exit(1)

print('\nClassification report:')
print(classification_report(y_true, y_pred, zero_division=0))

print('Confusion matrix:')
print(confusion_matrix(y_true, y_pred))

# Show top mismatches where predicted == 4 but true != 4
mismatch = df[(y_pred == 4) & (y_true != 4)]
print('\nExamples predicted as 4 but true != 4 (first 10):')
for idx in mismatch.index[:10]:
    print('---')
    print('True:', y_true.loc[idx])
    print('Text:', df['_text'].loc[idx][:200])
    print('Cleaned:', df['_cleaned'].loc[idx][:200])
    print('Pred probs (if available):')
    if hasattr(model, 'predict_proba'):
        try:
            probs = model.predict_proba(vec.transform([df['_cleaned'].loc[idx]]))[0]
            print(probs)
        except Exception as e:
            print('prob error:', e)

print('\nDone evaluation.')
