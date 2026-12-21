# Этот код находится в predict.py, а не в main.py
import sys
import joblib
model = joblib.load('model.joblib')
LABELS = {0:'negative',1:'positive'}
def classify(text):
    text = text.strip().lower()
    if not 1<=len(text)<=200:
        return 'Некорректный ввод'
    return LABELS[int(model.predict([text])[0])]
if '--interactive' in sys.argv:
    print(classify(input('Сообщение: ')))
else:
    for t in ['отличная игра','плохая игра','']:
        print(repr(t),'->',classify(t))
