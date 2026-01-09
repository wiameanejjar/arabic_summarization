from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
import torch
import logging

logging.basicConfig(level=logging.INFO)

def tokenize_dataset(dataset: Dataset, model_name: str, max_input=200, max_target=12):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    if "mbart" in model_name.lower():
        tokenizer.src_lang = "ar_AR"
        tokenizer.tgt_lang = "ar_AR"

    def tokenize_fn(examples):
        inputs = tokenizer(
            examples["text"],
            max_length=max_input,
            truncation=True,
            padding="max_length"
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                examples["summary"],
                max_length=max_target,
                truncation=True,
                padding="max_length"
            )
        inputs["labels"] = labels["input_ids"]
        return inputs

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["text", "summary"]
    )
    return tokenized, tokenizer

def train_transformer_model(model_name: str, train_dataset: Dataset, eval_dataset: Dataset, output_dir: str, compute_metrics_fn=None):
    tokenized_train, tokenizer = tokenize_dataset(train_dataset, model_name)
    tokenized_eval, _ = tokenize_dataset(eval_dataset, model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,    # j'ai changé les batch sizes pour éviter OOM
        gradient_accumulation_steps=3,
        num_train_epochs=3,
        predict_with_generate=True,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        generation_max_length=12,
        generation_num_beams=4,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        optim="adamw_torch",
        report_to="none",
        load_best_model_at_end=False,
        metric_for_best_model="eval_rouge1",
        greater_is_better=True,
        logging_first_step=True,
        log_level="info"
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn  
    )

    trainer.train()

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    return trainer, tokenizer