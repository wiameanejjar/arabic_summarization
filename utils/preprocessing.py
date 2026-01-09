import re
from datasets import Dataset

def remove_diacritics(text: str) -> str:
    if not isinstance(text, str):
        return ""
    diacritics = re.compile(r'[ًٌٍَُِّْـ]')
    return re.sub(diacritics, '', text)

def clean_arabic_text(text: str) -> str:
    text = remove_diacritics(text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\u0600-\u06FF\s.,؟!;:—\-]', '', text)
    return text.strip()

def preprocess_wikilingua(dataset_split) -> Dataset:
    def clean_batch(examples):
        sources = [clean_arabic_text(src) for src in examples["source"]]
        targets = [clean_arabic_text(tgt) for tgt in examples["target"]]
        valids = [len(src) > 0 and len(tgt) > 0 for src, tgt in zip(sources, targets)]
        return {
            "text": sources,
            "summary": targets,
            "valid": valids
        }
    
    # Appliquer le nettoyage par lots (batched=True)
    cleaned = dataset_split.map(
        clean_batch,
        batched=True,          # beaucoup plus rapide
        batch_size=1000,       # ajuste selon ta RAM
        num_proc=4             # utilise 4 cœurs CPU (optionnel mais utile)
    )
    
    filtered = cleaned.filter(lambda x: x["valid"])
    return filtered.remove_columns([col for col in filtered.column_names if col not in ["text", "summary"]])