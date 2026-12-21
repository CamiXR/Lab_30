import os
import sys
import joblib

MODEL_PATH = 'model.joblib'
LABELS = {0: 'negative', 1: 'positive'}
MAX_LEN = 200

if not os.path.exists(MODEL_PATH):
    raise SystemExit('Файл model.joblib не найден. Сначала выполните: python main.py')
model = joblib.load(MODEL_PATH)


def normalize(text):
    return str(text).strip().lower()


def is_valid(text):
    return 1 <= len(text) <= MAX_LEN


def classify(text):
    """Поведение из методички: метка или сообщение о некорректном вводе."""
    text = normalize(text)
    if not is_valid(text):
        return 'Некорректный ввод'
    return LABELS[int(model.predict([text])[0])]


def classify_proba(text):
    """Задание 3: метка + вероятности обоих классов."""
    text = normalize(text)
    if not is_valid(text):
        return None
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)
    probs = {LABELS[int(c)]: float(proba[i]) for i, c in enumerate(classes)}
    label = LABELS[int(classes[int(proba.argmax())])]
    return label, probs


def explain(text, top=5):
    """Какие слова толкнули решение в сторону negative / positive."""
    vec = model.named_steps['tfidfvectorizer']
    clf = model.named_steps['logisticregression']
    row = vec.transform([normalize(text)]).toarray()[0]
    names = vec.get_feature_names_out()
    coefs = clf.coef_[0]  # вклад в сторону класса 1 (positive)
    rows = [(names[j], float(row[j] * coefs[j])) for j in row.nonzero()[0]]
    if not rows:
        return 'все слова вне словаря: решение по свободному члену (смещению)'
    rows.sort(key=lambda r: r[1])
    neg = [f'{w} ({c:+.3f})' for w, c in rows[:top] if c < 0]
    pos = [f'{w} ({c:+.3f})' for w, c in reversed(rows[-top:]) if c > 0]
    return ('negative: ' + (', '.join(neg) or '-')
            + ' | positive: ' + (', '.join(pos) or '-'))


def format_result(text):
    out = classify_proba(text)
    if out is None:
        return 'Некорректный ввод'
    label, probs = out
    return f"{label}  (positive={probs['positive']:.3f}, negative={probs['negative']:.3f})"


# Задание 2: шесть контрольных сообщений и моя собственная разметка.
# В обучающий набор эти строки НЕ входят.
MANUAL_CASES = [
    ('', 'Некорректный ввод'),
    ('отличная графика и интересный сюжет', 'positive'),
    ('не плохая игра', 'positive'),
    ('графика красивая но всё тормозит и зависает', 'negative'),
    ('игра нормальная но денег не стоит', 'negative'),
    ('очень длинный отзыв без смысла ' * 8, 'Некорректный ввод'),
]


def run_table():
    print('| № | Сообщение | Ожидание | Ответ модели | P(neg) | P(pos) | Совпало |')
    print('|---|---|---|---|---|---|---|')
    for i, (text, expected) in enumerate(MANUAL_CASES, 1):
        shown = text if len(text) <= 45 else text[:42] + '...'
        shown = shown.replace('|', '/') or '(пустая строка)'
        out = classify_proba(text)
        if out is None:
            got, pn, pp = 'Некорректный ввод', '-', '-'
        else:
            label, probs = out
            got = label
            pn, pp = f"{probs['negative']:.3f}", f"{probs['positive']:.3f}"
        ok = 'да' if got == expected else 'нет'
        print(f'| {i} | {shown} | {expected} | {got} | {pn} | {pp} | {ok} |')


if '--table' in sys.argv:
    run_table()
elif '--interactive' in sys.argv:
    raw = input('Сообщение: ')
    print(format_result(raw))
    if '--why' in sys.argv and is_valid(normalize(raw)):
        print('Вклад слов:', explain(raw))
else:
    for t in ['отличная игра', 'плохая игра', '']:
        print(repr(t), '->', classify(t))