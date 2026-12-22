from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch


app = FastAPI()

model = AutoModelForSequenceClassification.from_pretrained('./fine_tuned_model')
tokenizer = AutoTokenizer.from_pretrained('./fine_tuned_model')

model.eval()


class PredictionRequest(BaseModel):
    text: str


@app.post('/predict')
def predict(request: PredictionRequest):
    text = request.text

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=128,
        return_tensors='pt'
        )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    prediction = torch.argmax(probs, dim=1).item()

    label_map = {0: 'Negative', 1: 'Positive'}

    return {
        'prediction': label_map[prediction],
        'probabilities': {
            'Negative': probs[0][0].item(),
            'Positive': probs[0][1].item()
        }
    }
