import joblib
import pandas as pd
import re
import string
import sys
from nltk.corpus import stopwords

# helper clean_text same as app.py
try:
    stop_words = set(stopwords.words('english'))
except Exception as e:
    # if stopwords not available, use small fallback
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
try:
    model = joblib.load(MODEL_PATH)
    vec = joblib.load(VEC_PATH)
except Exception as e:
    print('Error loading model/vectorizer:', e)
    sys.exit(1)

print('Model type:', type(model))
if hasattr(model, 'classes_'):
    print('Model classes:', model.classes_)
    print('Number of classes:', len(model.classes_))
else:
    print('Model has no classes_ attribute')

print('\nVectorizer info:')
try:
    if hasattr(vec, 'vocabulary_'):
        print('Vocab size:', len(vec.vocabulary_))
    elif hasattr(vec, 'get_feature_names_out'):
        print('Vocab size:', len(vec.get_feature_names_out()))
    else:
        print('Unknown vectorizer structure')
except Exception as e:
    print('Error inspecting vectorizer:', e)

print('\nLoading CSV...')
try:
    df = pd.read_csv(CSV_PATH)
except Exception as e:
    print('Error loading CSV:', e)
    sys.exit(1)

print('CSV shape:', df.shape)
print('Columns:', df.columns.tolist()[:30])

if 'NSQF Level' in df.columns:
    print('NSQF Level dtype:', df['NSQF Level'].dtype)
    print('NSQF Level value counts:\n', df['NSQF Level'].value_counts(dropna=False).head(20))
else:
    print('No NSQF Level column in CSV')

# Prepare cleaned text column (same as model pipeline)
text_col = None
for col in ['Certificate Description', 'Description', 'Title', 'Name']:
    if col in df.columns:
        text_col = col
        break
if text_col is None:
    # fallback: first object dtype column
    obj_cols = [c for c in df.columns if df[c].dtype == 'object']
    if len(obj_cols) > 0:
        text_col = obj_cols[0]

print('Using text column:', text_col)
if text_col is None:
    print('No text column found to run diagnostics.')
    sys.exit(1)

cleaned = df[text_col].fillna('').astype(str).apply(clean_text)
df['_cleaned'] = cleaned

empty_count = (df['_cleaned'].str.strip() == '').sum()
print('Empty cleaned texts:', empty_count, 'of', len(df))

# Show a few examples
print('\nSample original -> cleaned:')
for i in range(min(5, len(df))):
    print('---')
    print(df[text_col].astype(str).iloc[i][:200])
    print('-->')
    print(df['_cleaned'].iloc[i][:200])

# Model predictions on sample cleaned texts
print('\nSample predictions:')
for i in range(min(10, len(df))):
    s = df['_cleaned'].iloc[i]
    X = vec.transform([s])
    try:
        pred = model.predict(X)
    except Exception as e:
        pred = f'predict error: {e}'
    print(i, 'pred->', pred)
    if hasattr(model, 'predict_proba'):
        try:
            probs = model.predict_proba(X)[0]
            print(' probs->', probs)
        except Exception as e:
            print(' predict_proba error:', e)

# If model predicts same class for all, show baseline frequency
if hasattr(model, 'classes_') and len(model.classes_) > 0:
    majority = df['NSQF Level'].mode().iloc[0] if 'NSQF Level' in df.columns else None
    print('\nDataset majority class (from CSV):', majority)
    if 'NSQF Level' in df.columns:
        print('Majority class proportion:', (df['NSQF Level'] == majority).mean())

print('\nDone diagnostics.')
