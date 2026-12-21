# Шаг 1. Подготовьте данные
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

RANDOM_STATE = 42
LABELS = {0: 'negative', 1: 'positive'}

df = pd.read_csv('reviews.csv').dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str).str.strip().str.lower()
df['label'] = df['label'].astype(int)
df = df[df['text'] != '']
if (df.groupby('text')['label'].nunique() > 1).any():
    raise ValueError('Исправьте противоречивую разметку')
df = df.drop_duplicates('text')
if set(df['label']) != {0, 1} or df['label'].value_counts().min() < 8:
    raise ValueError('Нужно минимум 8 примеров каждого класса')
df.to_csv('clean.csv', index=False)
print('Чистые строки:', len(df))
print('Баланс классов:', {LABELS[k]: int(v) for k, v in df['label'].value_counts().items()})

# Шаг 2. Обучите и сохраните модель
Xtr, Xte, ytr, yte = train_test_split(df['text'], df['label'],
                                     test_size=0.25, stratify=df['label'],
                                     random_state=RANDOM_STATE)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                      LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
model.fit(Xtr, ytr)
pred = model.predict(Xte)
score = accuracy_score(yte, pred)
cm = confusion_matrix(yte, pred, labels=[0, 1])
result = f'Accuracy: {score:.3f}\nMatrix:\n{cm}\n'
print(result)

# Шаг 2б. Дополнение к заданию 2: отчёт по классам и разбор ошибок теста
report = classification_report(yte, pred, labels=[0, 1],
                               target_names=['negative', 'positive'], zero_division=0)
print(report)

test_df = pd.DataFrame({'text': Xte.to_numpy(), 'fact': yte.to_numpy(), 'pred': pred})
test_df['fact'] = test_df['fact'].map(LABELS)
test_df['pred'] = test_df['pred'].map(LABELS)
test_df.to_csv('test_predictions.csv', index=False)
errors = test_df[test_df['fact'] != test_df['pred']]
print('Ошибок на тесте:', len(errors))
if not errors.empty:
    print(errors.to_string(index=False))

with open('metrics.txt', 'w', encoding='utf-8') as f:
    f.write(result)
    f.write(f'\nTrain: {len(Xtr)}  Test: {len(Xte)}  random_state={RANDOM_STATE}\n\n')
    f.write(report + '\n')
    f.write(f'Ошибок на тесте: {len(errors)}\n')
    if not errors.empty:
        f.write(errors.to_string(index=False) + '\n')

joblib.dump(model, 'model.joblib')
print('Сохранено: clean.csv, metrics.txt, test_predictions.csv, model.joblib')
