from evaluate import load
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.metrics import f1_score
import torch
import numpy as np

def compute_rouge_and_f1(model_name_or_path, dataset, max_input=200, max_target=12, num_beams=4):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path).to("cuda" if torch.cuda.is_available() else "cpu")

    predictions = []
    references = []

    for i in range(len(dataset)):
        inputs = tokenizer(
            dataset[i]["text"],
            return_tensors="pt",
            max_length=max_input,
            truncation=True,
            padding="max_length"
        ).to(model.device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_length=max_target,
                num_beams=num_beams,
                early_stopping=True
            )
        pred = tokenizer.decode(generated[0], skip_special_tokens=True)
        ref = dataset[i]["summary"]
        predictions.append(pred)
        references.append(ref)

    # ROUGE
    rouge = load("rouge")
    rouge_scores = rouge.compute(
        predictions=predictions,
        references=references,
        rouge_types=["rouge1", "rouge2", "rougeL", "rougeLsum"],
        use_aggregator=True
    )
    rouge_result = {k: round(v * 100, 2) for k, v in rouge_scores.items()}

    # F1-score (word-level overlap)
    pred_words = [set(p.split()) for p in predictions]
    ref_words = [set(r.split()) for r in references]
    all_pred = []
    all_ref = []
    for p, r in zip(pred_words, ref_words):
        vocab = list(p | r)
        if not vocab:
            continue
        p_vec = [1 if w in p else 0 for w in vocab]
        r_vec = [1 if w in r else 0 for w in vocab]
        all_pred.extend(p_vec)
        all_ref.extend(r_vec)

    f1 = f1_score(all_ref, all_pred, average='macro') * 100 if all_pred else 0.0
    rouge_result["f1_score"] = round(f1, 2)

    return rouge_result
