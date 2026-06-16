import math
import os
from dataclasses import dataclass

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, get_cosine_with_min_lr_schedule_with_warmup, set_seed
from trl import SFTConfig, SFTTrainer


MODEL_NAME = "NlpHUST/gpt2-vietnamese"
DATA_FILES = {
    "train": os.path.join("dataset", "train.json"),
    "validation": os.path.join("dataset", "valid.json"),
}
OUTPUT_DIR = "./gpt2-vietnamese-sft-trainer-lora"
MODEL_CACHE_DIR = "./hf_cache/model"
SAFE_EOS_ID = 50256
IGNORE_TOKEN_ID = -100
SEED = 42


@dataclass(frozen=True)
class TrainConfig:
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    min_lr_rate: float = 0.1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 25
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 2
    max_length: int = 1024


@dataclass(frozen=True)
class LoraTrainConfig:
    r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("c_attn",)
    fan_in_fan_out: bool = True


def make_prompt(query: str) -> str:
    return f"### Câu hỏi:\n{query.strip()}\n\n### Trả lời:\n"


def tokenize_example(example, tokenizer):
    prompt_ids = tokenizer(
        make_prompt(example["query_vi"]),
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]
    response_ids = tokenizer(
        example["response_vi"].strip(),
        add_special_tokens=False,
        truncation=False,
    )["input_ids"] + [SAFE_EOS_ID]

    input_ids = prompt_ids + response_ids
    labels = [IGNORE_TOKEN_ID] * len(prompt_ids) + response_ids

    return {
        "input_ids": input_ids,
        "labels": labels,
        "length": len(input_ids),
    }


def is_valid_example(example, max_length: int):
    return example["length"] <= max_length and any(label != IGNORE_TOKEN_ID for label in example["labels"])


def load_tokenized_dataset(tokenizer, max_length: int):
    dataset = load_dataset("json", data_files=DATA_FILES)
    tokenized = dataset.map(
        tokenize_example,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing dataset",
    )
    filtered = tokenized.filter(
        is_valid_example,
        fn_kwargs={"max_length": max_length},
        desc=f"Filtering examples longer than {max_length} tokens",
    )
    return filtered.remove_columns(["length"])



def configure_tokenizer(tokenizer):
    tokenizer.eos_token_id = SAFE_EOS_ID
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.eos_token = tokenizer.decode([SAFE_EOS_ID])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"


def configure_model_tokens(model):
    model.config.eos_token_id = SAFE_EOS_ID
    model.config.pad_token_id = SAFE_EOS_ID
    model.generation_config.eos_token_id = SAFE_EOS_ID
    model.generation_config.pad_token_id = SAFE_EOS_ID


def main():
    set_seed(SEED)
    cfg = TrainConfig()
    lora_cfg = LoraTrainConfig()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE_DIR)
    configure_tokenizer(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=MODEL_CACHE_DIR,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False
    configure_model_tokens(model)

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    max_length = min(cfg.max_length, getattr(model.config, "n_positions", cfg.max_length))
    dataset = load_tokenized_dataset(tokenizer, max_length)

    peft_config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=list(lora_cfg.target_modules),
        fan_in_fan_out=lora_cfg.fan_in_fan_out,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        optim="adamw_torch",
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        logging_steps=cfg.logging_steps,
        report_to="tensorboard",
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        label_names=["labels"],
        max_length=cfg.max_length,
        packing=False,
        dataset_num_proc=2,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=IGNORE_TOKEN_ID,
        padding="longest",
        pad_to_multiple_of=8,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        peft_config=peft_config,
    )

    steps_per_epoch = len(trainer.get_train_dataloader())
    num_training_steps = math.ceil(steps_per_epoch / training_args.gradient_accumulation_steps) * training_args.num_train_epochs
    num_warmup_steps = math.ceil(num_training_steps * training_args.warmup_ratio)
    trainer.create_optimizer()
    trainer.lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        trainer.optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        min_lr_rate=cfg.min_lr_rate,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Training complete. Model saved at: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
