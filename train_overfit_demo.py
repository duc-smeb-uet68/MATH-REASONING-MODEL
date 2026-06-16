import os
import re
from dataclasses import dataclass

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, set_seed
from trl import SFTConfig, SFTTrainer, clone_chat_template


MODEL_NAME = "NlpHUST/gpt2-vietnamese"
CHAT_TEMPLATE_SOURCE = "Qwen/Qwen3-0.6B"
TRAIN_FILE = os.path.join("dataset", "train.json")
OUTPUT_DIR = "./gpt2-vietnamese-overfit-10-samples"
MODEL_CACHE_DIR = "./hf_cache/model"
SAFE_EOS_ID = 50256
SEED = 42
NUM_SAMPLES = 10


@dataclass(frozen=True)
class TrainConfig:
    num_train_epochs: int = 100
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-3
    warmup_ratio: float = 0.0
    weight_decay: float = 0.0
    logging_steps: int = 1
    save_steps: int = 25
    save_total_limit: int = 2
    max_length: int = 1024


@dataclass(frozen=True)
class LoraTrainConfig:
    r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = ("c_attn",)
    fan_in_fan_out: bool = True


def to_conversation(example):
    return {
        "messages": [
            {"role": "user", "content": example["query_vi"].strip()},
            {"role": "assistant", "content": example["response_vi"].strip()},
        ]
    }


def load_overfit_dataset():
    dataset = load_dataset("json", data_files={"train": TRAIN_FILE})["train"]
    dataset = dataset.select(range(min(NUM_SAMPLES, len(dataset))))
    return dataset.map(to_conversation, remove_columns=dataset.column_names)


def sync_token_config(model, tokenizer):
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.bos_token_id = tokenizer.bos_token_id


def load_saved_model(adapter_dir):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, cache_dir=MODEL_CACHE_DIR)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = SAFE_EOS_ID

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=MODEL_CACHE_DIR,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    base_model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(base_model, adapter_dir)
    sync_token_config(model, tokenizer)
    model.eval()

    if not torch.cuda.is_available():
        model.to("cpu")

    return model, tokenizer


class AnswerPatternStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.pattern = re.compile(r"Đáp án là:\s*[^\n<]+")

    def __call__(self, input_ids, scores, **kwargs):
        generated_ids = input_ids[0][self.prompt_length:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        return bool(self.pattern.search(generated_text))


def trim_after_answer(text):
    match = re.search(r"Đáp án là:\s*[^\n<]+", text)
    if match:
        return text[:match.end()].strip()
    return text.split("<|im_end|>", 1)[0].strip()


def get_stop_token_ids(tokenizer):
    stop_token_ids = []
    for token in ("<|im_end|>", tokenizer.eos_token):
        if token is None:
            continue
        token_ids = tokenizer.encode(token, add_special_tokens=False)
        if len(token_ids) == 1:
            stop_token_ids.append(token_ids[0])
    return list(dict.fromkeys(stop_token_ids))


def generate_answer(model, tokenizer, query, max_new_tokens=256):
    model.eval()
    messages = [{"role": "user", "content": query.strip()}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    prompt_length = inputs["input_ids"].shape[-1]
    stopping_criteria = StoppingCriteriaList([
        AnswerPatternStoppingCriteria(tokenizer, prompt_length),
    ])

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=4,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=get_stop_token_ids(tokenizer),
            stopping_criteria=stopping_criteria,
        )

    generated_ids = output_ids[0][prompt_length:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False).strip()
    return trim_after_answer(generated_text)


def main():
    set_seed(SEED)
    cfg = TrainConfig()
    lora_cfg = LoraTrainConfig()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE_DIR)
    tokenizer.pad_token_id = SAFE_EOS_ID
    tokenizer.eos_token_id = SAFE_EOS_ID
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=MODEL_CACHE_DIR,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False

    model, tokenizer, added_tokens = clone_chat_template(
        model,
        tokenizer,
        CHAT_TEMPLATE_SOURCE,
        resize_to_multiple_of=64,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    sync_token_config(model, tokenizer)

    if added_tokens:
        print(f"Added {len(added_tokens)} chat-template tokens to tokenizer.")

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    dataset = load_overfit_dataset()
    print(f"Overfitting on {len(dataset)} samples.")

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
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        optim="adamw_torch",
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        logging_steps=cfg.logging_steps,
        report_to="tensorboard",
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        label_names=["labels"],
        max_length=cfg.max_length,
        assistant_only_loss=True,
        completion_only_loss=False,
        packing=True,
        dataset_num_proc=1,
        dataloader_num_workers=0,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Overfit demo complete. Model saved at: {OUTPUT_DIR}")

    print("Loading saved model for inference.")
    saved_model, saved_tokenizer = load_saved_model(OUTPUT_DIR)

    sample_messages = dataset[0]["messages"]
    sample_query = sample_messages[0]["content"]
    expected_answer = sample_messages[1]["content"]
    generated_answer = generate_answer(saved_model, saved_tokenizer, sample_query)

    print("\n===== Inference on first overfit sample from saved model =====")
    print(f"Query:\n{sample_query}")
    print(f"\nExpected:\n{expected_answer}")
    print(f"\nGenerated:\n{generated_answer}")


if __name__ == "__main__":
    main()
