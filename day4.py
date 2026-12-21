from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
from prepairing_data import get_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

model_name = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,
            attn_implementation="eager"
            )

model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


def tokenize_texts(texts, max_length=128):
    return tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors='pt'
        )


texts = [
    "This movie was great!",
    "Terrible movie, waste of time."
]

tokens = tokenize_texts(texts).to(device)

print(f'Shape: {tokens["input_ids"].shape}')
print(f'Attention mask:\n{tokens["attention_mask"]}')
print(f'CLS token: {tokenizer.cls_token} (ID: {tokenizer.cls_token_id})')
print(f'SEP token: {tokenizer.sep_token} (ID: {tokenizer.sep_token_id})')
print(f'PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})')
print()


with torch.no_grad():
    outputs = model(**tokens)

print(f'Количество слоёв: {len(outputs.attentions)}')
print(f'Форма attention для слоя 0: {outputs.attentions[0].shape}')
print()


def get_cls_embeddings(texts, batch_size=32):
    all_cls_embeddings = list()

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        tokens = tokenize_texts(batch).to(device)

        with torch.no_grad():
            outputs = model(**tokens)

        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        all_cls_embeddings.append(cls_embeddings.cpu().numpy())

    return np.vstack(all_cls_embeddings)


texts = [
    "This movie was absolutely amazing!",
    "Terrible movie, waste of time.",
    "I really enjoyed this film.",
    "The movie was boring and disappointing.",
    "Excellent acting and a great story.",
    "I hated every minute of this movie."
]

embeddings = get_cls_embeddings(texts)

print("Размерность:", embeddings.shape)

for text, embedding in zip(texts, embeddings):
    print("Текст:", text)
    print("Эмбеддинг:", embedding[:5])
    print("Размер вектора:", embedding.shape)
    print()

def main():
    X_train, X_test, y_train, y_test = get_data()

    X_train_embeddings = get_cls_embeddings(X_train)
    X_test_embeddings = get_cls_embeddings(X_test)

    linreg_model = LogisticRegression(max_iter=1000)
    linreg_model.fit(X_train_embeddings, y_train)

    import joblib

    joblib.dump(linreg_model, "baseline_model.pkl")

    y_pred = linreg_model.predict(X_test_embeddings)

    f1 = f1_score(y_test, y_pred, average='macro')

    print('Classification_report', classification_report(y_test, y_pred))
    print('F1', f1)

    with open('baseline_results.txt', 'w', encoding='utf-8') as file:
        file.write(f"Macro F1: {f1:.4f}\n")
        file.write(classification_report(y_test, y_pred))


if __name__ == '__main__':
    main()
