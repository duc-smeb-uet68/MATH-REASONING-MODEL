import os
import re
from dataclasses import dataclass

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    get_cosine_with_min_lr_schedule_with_warmup,
    set_seed,
)

from transformers.trainer_pt_utils import LabelSmoother


SAFE_EOS_ID = 50256
IGNORE_TOKEN_ID = LabelSmoother.ignore_index

MODEL_NAME = "NlpHUST/gpt2-vietnamese"
DATA_DIR = os.path.join("..", "dataset")
OUTPUT_DIR = "./gpt2-vietnamese-sft-output"
MAX_LENGTH = 1024
SEED = 42
NUMBER_PATTERN = re.compile(r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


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


@dataclass(frozen=True)
class LoraTrainConfig:
    r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("c_attn",)
    fan_in_fan_out: bool = True


def make_prompt(query: str, boxed_force: bool = True) -> str:
    system_content = (
        "Bạn là một trợ lý hữu ích và an toàn. "
        "Bạn là chuyên gia về toán học và giải tích. "
        "Hãy suy nghĩ bài toán từng bước và đặt đáp án cuối cùng sau cụm 'Đáp số là:'. "
        "Đáp án cuối cùng chỉ nên chứa kết quả, không kèm giải thích hoặc đơn vị, trừ khi đề bài yêu cầu cụ thể."
    )

    return (
        "Vai trò:\n"
        f"{system_content}\n"
        "Câu hỏi:\n"
        f"{query.strip()}\n"
        "Lời giải:\n"
    )


def tokenize_example(example, tokenizer):
    prompt = make_prompt(example["query_vi"])
    response = example["response_vi"].strip() +'\n' + tokenizer.eos_token
    full_text = prompt + response

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    tokenized = tokenizer(
        full_text,
        truncation=False,
        # max_length=MAX_LENGTH,
        add_special_tokens=False,
    )

    input_ids = tokenized["input_ids"]
    labels = input_ids.copy()
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [IGNORE_TOKEN_ID] * prompt_len

    return {
        "input_ids": input_ids,
        # "attention_mask": tokenized["attention_mask"],
        "labels": labels,
    }


def extract_number(text):
    if text is None:
        return None

    matches = NUMBER_PATTERN.findall(str(text).replace("−", "-"))
    if not matches:
        return None

    value = matches[-1].replace(",", ".")
    try:
        return float(value)
    except ValueError:
        return None


def get_gold_answer(example):
    for key in ("answer_vi", "answer", "gold", "label"):
        if key in example:
            answer = extract_number(example[key])
            if answer is not None:
                return answer
    return extract_number(example.get("response_vi"))


def score_prediction(prediction, gold):
    predicted = extract_number(prediction)
    if predicted is None or gold is None:
        return 0

    relative_error = abs(predicted - gold) / max(1.0, abs(gold))
    if relative_error <= 0.01:
        return 10
    if relative_error <= 0.10:
        return 5
    if relative_error <= 0.50:
        return 1
    return 0


@torch.inference_mode()
def generate_response(query, tokenizer, model, max_new_tokens=512):
    prompt = make_prompt(query)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=False,
        # max_length=MAX_LENGTH,
        add_special_tokens=False,
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    prompt_length = inputs["input_ids"].shape[1]

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.05,
    )
    generated_ids = output_ids[0, prompt_length:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def evaluate_required_score(model, tokenizer, dataset, max_new_tokens=512):
    model.eval()
    raw_score = 0
    rows = []

    for example in dataset:
        prediction = generate_response(example["query_vi"], tokenizer, model, max_new_tokens=max_new_tokens)
        gold = get_gold_answer(example)
        score = score_prediction(prediction, gold)
        raw_score += score
        rows.append({
            "query": example["query_vi"],
            "prediction": prediction,
            "gold": gold,
            "score": score,
        })

    n_examples = len(dataset)
    return {
        "raw_score": raw_score,
        "max_raw_score": 10 * n_examples,
        "score_10": raw_score / n_examples if n_examples else 0,
        "details": rows,
    }


def main():
    set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token_id = SAFE_EOS_ID
    tokenizer.eos_token_id = SAFE_EOS_ID
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
    )
    
    # model.config.pad_token_id = tokenizer.eos_token_id
    # model.config.eos_token_id = tokenizer.eos_token_id
    # model.config.bos_token_id = tokenizer.bos_token_id

    # model.generation_config.pad_token_id = tokenizer.pad_token_id
    # model.generation_config.eos_token_id = tokenizer.eos_token_id
    # model.generation_config.bos_token_id = tokenizer.bos_token_id

    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraTrainConfig()
    lora_config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=list(lora_cfg.target_modules),
        fan_in_fan_out=lora_cfg.fan_in_fan_out,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={
            "train": "/kaggle/input/datasets/duclh005/clean-data/train.json",
            "validation": "/kaggle/input/datasets/duclh005/clean-data/validation.json",
            "test": "/kaggle/input/datasets/duclh005/clean-data/test.json",
        },
    )

    tokenized_dataset = dataset.map(
        lambda example: tokenize_example(example, tokenizer),
        remove_columns=dataset["train"].column_names,
    )

    cfg = TrainConfig()
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        fp16=True,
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
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False,
        push_to_hub=True,
        hub_model_id="hongduc05/vietnam-math-model",# thay vào đây 
        hub_strategy="every_save",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=IGNORE_TOKEN_ID,
        padding="longest",
        pad_to_multiple_of=8,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
    )

    step_in_epoch = len(trainer.get_train_dataloader())
    num_training_steps = (
        (step_in_epoch + training_args.gradient_accumulation_steps - 1)
        // training_args.gradient_accumulation_steps
        * training_args.num_train_epochs
    )
    trainer.create_optimizer()
    trainer.lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        trainer.optimizer,
        num_warmup_steps=training_args.warmup_steps,
        num_training_steps=num_training_steps,
        min_lr_rate=cfg.min_lr_rate,
    )

    trainer.train()

    test_metrics = trainer.evaluate(eval_dataset=tokenized_dataset["test"], metric_key_prefix="test")
    print(test_metrics)

    # required_score = evaluate_required_score(model, tokenizer, dataset["test"])
    # print({
    #     "raw_score": required_score["raw_score"],
    #     "max_raw_score": required_score["max_raw_score"],
    #     "score_10": required_score["score_10"],
    # })

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Training complete. Model saved at: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()