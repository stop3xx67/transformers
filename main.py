from transformers import AutoTokenizer
import torch

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

text = "This movie was absolutely amazing!"

tokens = tokenizer(text)

input_ids = tokens["input_ids"]
print('Количество токенов:', len(input_ids))
print('Токены:', input_ids)

decoded = tokenizer.decode(input_ids)
print('Декодированные токены:', decoded)


def tokenize_texts(texts, max_length=128):
    return tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt"
    )


texts = [
    "This movie was great!",
    "Terrible movie, waste of time."
]

tokens = tokenize_texts(texts)
print(f'Shape: {tokens["input_ids"].shape}')

print(f'Attention mask:\n{tokens["attention_mask"]}')

print(f'CLS token: {tokenizer.cls_token} (ID: {tokenizer.cls_token_id})')
print(f'SEP token: {tokenizer.sep_token} (ID: {tokenizer.sep_token_id})')
print(f'PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})')

single = tokenizer(text, return_tensors="pt")
print(f'Input IDs: {single["input_ids"]}')
print(f'Decoded: {tokenizer.decode(single["input_ids"][0])}')

def explain_tokenization(text, tokenizer):
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.convert_tokens_to_ids(tokens)

    print("Исходный текст:", text)
    print("Токены:", tokens)
    print("IDs:", ids)
    print("Количество токенов:", len(tokens))


explain_tokenization("Transformers are amazing!", tokenizer)