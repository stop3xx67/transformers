from transformers import AutoModelForSequenceClassification, AutoTokenizer
import joblib
import torch
from day4 import get_cls_embeddings
from prepairing_data import get_data
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, f1_score, accuracy_score
import pandas as pd


model_ft = AutoModelForSequenceClassification.from_pretrained('./fine_tuned_model')
tokenizer = AutoTokenizer.from_pretrained('./fine_tuned_model')

model_ft.eval()

baseline_model = joblib.load('./baseline_model.pkl')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_ft.to(device)

def predict_fine_tuned(texts, model, tokenizer):
    if isinstance(texts, str):
        texts = [texts]

    predictions = list()

    for text in texts:
        inputs = tokenizer(
            text,
            truncation=True,
            max_length=128,
            return_tensors='pt'
            ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        proba = torch.softmax(outputs.logits, dim=1)

        prediction = torch.argmax(proba, dim=1).item()
        predictions.append({
            'text': text,
            'prediction': prediction,
            'probabilities': proba[0].tolist()
            })

    return predictions


def predict_baseline(texts, baseline_model, embedding_model):
    if isinstance(texts, str):
        texts = [texts]

    cls_embeddings = embedding_model(texts)

    probs = baseline_model.predict_proba(cls_embeddings)
    predictions = baseline_model.predict(cls_embeddings)

    results = list()

    for i, v in enumerate(predictions):
        results.append({
            'text': texts[i],
            'prediction': v,
            'probabilities': probs[i].tolist()
            })

    return results


test_texts = [
    "This movie was absolutely fantastic!",
    "Terrible, waste of my time.",
    "It was okay, nothing special.",
    "Best film I've seen this year!",
    "Boring and too long."
]


preds_ft = predict_fine_tuned(
    test_texts, model_ft, tokenizer
)

preds_baseline = predict_baseline(
    test_texts, baseline_model, get_cls_embeddings
)


for i, text in enumerate(test_texts):
    print(f'\nТекст: {text}')
    print(f'Fine-tuned: {preds_ft[i]["prediction"]} (probs: {preds_ft[i]["probabilities"]})')
    print()
    print(f'Baseline: {preds_baseline[i]["prediction"]}')
    print(f'Совпадают: {preds_ft[i]["prediction"] == preds_baseline[i]["prediction"]}')


_, X_test, _, y_test = get_data()
#
preds_ft_all = predict_fine_tuned(
    X_test,
    model_ft,
    tokenizer
    )

preds_baseline_all = predict_baseline(
    X_test,
    baseline_model,
    get_cls_embeddings
    )

#
y_pred_ft = [pred["prediction"] for pred in preds_ft_all]
y_pred_baseline = [pred["prediction"] for pred in preds_baseline_all]

cm_ft = confusion_matrix(y_test, y_pred_ft)
cm_baseline = confusion_matrix(y_test, y_pred_baseline)


plt.figure(figsize=(8, 6))
sns.heatmap(cm_ft, annot=True, fmt='d', cmap='Blues')

plt.title('Confusion Matrix - Fine-tuned BERT')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.savefig('graphics/confusion_matrix_finetuned.png')
plt.close()


plt.figure(figsize=(8, 6))
sns.heatmap(cm_baseline, annot=True, fmt='d', cmap='Blues')

plt.title('Confusion Matrix - Baseline')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.savefig('graphics/confusion_matrix_baseline.png')
plt.close()


print(classification_report(y_test, y_pred_ft))
print(classification_report(y_test, y_pred_baseline))

f1_score_ft = f1_score(y_test, y_pred_ft, average='macro')
f1_score_baseline = f1_score(y_test, y_pred_baseline, average='macro')

accuracy_score_ft = accuracy_score(y_test, y_pred_ft)
accuracy_score_baseline = accuracy_score(y_test, y_pred_baseline)

improvement = (f1_score_ft - f1_score_baseline) / f1_score_baseline * 100


with open('comparison_results.txt', 'w', encoding='utf-8') as f:
    f.write('=== Fine-tuned Model ===\n')
    f.write(f'Macro F1: {f1_score_ft:.4f}\n')
    f.write(f'Accuracy: {accuracy_score_ft:.4f}\n\n')

    f.write('=== Baseline Model ===\n')
    f.write(f'Macro F1: {f1_score_baseline:.4f}\n')
    f.write(f'Accuracy: {accuracy_score_baseline:.4f}\n\n')

    f.write(f'F1 Improvement: {improvement:.2f}%\n')


df_test = pd.DataFrame({
    'text': X_test,
    'true_label': y_test,
    'pred_label': y_pred_ft
    })

df_test.to_csv('test_predictions.csv', index=False)