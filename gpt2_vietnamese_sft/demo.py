import os
import random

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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)


IGNORE_TOKEN_ID = LabelSmoother.ignore_index
MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_CACHE_PATH = os.path.join(PROJECT_ROOT, "hf_cache", "model")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "qwen3-1.7b-overfit-demo")
DATA_FILE = os.path.join(PROJECT_ROOT, "dataset", "train.json")
MAX_LENGTH = 4096
SEED = 42
NUM_SAMPLES = 10


class TrainConfig:
    num_train_epochs = 100
    per_device_train_batch_size = 1
    gradient_accumulation_steps = 1
    learning_rate = 2e-4
    min_lr_rate = 0.1
    warmup_ratio = 0.0
    weight_decay = 0.0
    logging_steps = 1
    save_total_limit = 1


class LoraTrainConfig:
    r = 128
    lora_alpha = 256
    lora_dropout = 0.05
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    bias = "none"


def make_prompt_template(user_prompt, think=None, respond=None, boxed_force=True, add_system=True):
    messages = []
    if add_system:
        system_content = (
            "Bạn là một trợ lý hữu ích và an toàn. "
            "Bạn là Qwen do Alibaba phát triển. "
            "Bạn là chuyên gia về giải tích (giới hạn, đạo hàm, tích phân, phương trình vi phân). "
        )
        if boxed_force:
            system_content += (
                "Hãy suy luận từng bước và đặt đáp án cuối cùng trong \\boxed{}. "
                "\\boxed{} chỉ được chứa đáp án cuối cùng (số, biểu thức hoặc giá trị), "
                "không kèm giải thích hay đơn vị trừ khi đề bài yêu cầu cụ thể."
            )
        messages.append({"role": "system", "content": system_content})

    messages.append({"role": "user", "content": user_prompt})

    assistant_content = ""
    if think is not None:
        assistant_content += f"<think>\n{think}\n</think>\n"
    if respond is not None:
        if think is None:
            assistant_content += "<think>\n\n</think>\n"
        assistant_content += respond
    if assistant_content:
        messages.append({"role": "assistant", "content": assistant_content})

    return messages


def mask_step_numbers(tokenizer, prompt_text, input_ids, labels, step_pref="### Step ", ignore_id=IGNORE_TOKEN_ID):
    step_token_ids = tokenizer(step_pref, add_special_tokens=False)["input_ids"]
    positions = []
    search_text_pos = 0
    search_input_pos = 0

    while True:
        idx = prompt_text.find(step_pref, search_text_pos)
        if idx == -1:
            break

        step_pos = None
        for i in range(search_input_pos, len(input_ids) - len(step_token_ids) + 1):
            if input_ids[i:i + len(step_token_ids)] == step_token_ids:
                step_pos = i
                break

        if step_pos is None:
            search_text_pos = idx + len(step_pref)
            continue

        colon_idx = prompt_text.find(":", idx)
        if colon_idx == -1:
            break

        num_text = prompt_text[idx + len(step_pref):colon_idx]
        num_token_ids = tokenizer(num_text, add_special_tokens=False)["input_ids"]
        positions.append((step_pos + len(step_token_ids), len(num_token_ids)))

        search_text_pos = colon_idx + 1
        search_input_pos = step_pos + len(step_token_ids) + len(num_token_ids)

    if not positions:
        return labels

    keep_idx = random.randrange(len(positions))
    for i, (start, length) in enumerate(positions):
        if i == keep_idx:
            continue
        for j in range(start, start + length):
            labels[j] = ignore_id

    return labels


def mask_words_after_double_newline(tokenizer, input_ids, labels, words_to_mask, mask_ratio, ignore_id=IGNORE_TOKEN_ID):
    sequence_token_ids = {
        word: tokenizer(word, add_special_tokens=False)["input_ids"]
        for word in words_to_mask
    }
    candidate_spans = []
    search_input_pos = 0

    while search_input_pos < len(input_ids):
        matched = False
        for seq_ids in sequence_token_ids.values():
            seq_len = len(seq_ids)
            if search_input_pos + seq_len <= len(input_ids) and input_ids[search_input_pos:search_input_pos + seq_len] == seq_ids:
                candidate_spans.append((search_input_pos, search_input_pos + seq_len))
                search_input_pos += seq_len
                matched = True
                break
        if not matched:
            search_input_pos += 1

    total = len(candidate_spans)
    num_mask = int(total * mask_ratio)
    spans_to_mask = set(random.sample(range(total), num_mask)) if num_mask > 0 else set()

    for i, (start, end) in enumerate(candidate_spans):
        if i in spans_to_mask:
            for j in range(start, end):
                labels[j] = ignore_id

    return labels


def get_field(example, primary, fallback):
    value = example.get(primary)
    if value is None:
        value = example.get(fallback)
    return value


def format_example(example, tokenizer, mask=True):
    query = get_field(example, "query", "query_vi")
    response = get_field(example, "response", "response_vi")

    messages = make_prompt_template(
        query,
        think="",
        respond=response,
        boxed_force=False,
    )
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False)
    tokenized = tokenizer(
        prompt_text,
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=False,
    )
    input_ids = tokenized["input_ids"]

    think_token_id = tokenizer("<think>", add_special_tokens=False)["input_ids"][0]
    try:
        think_start_pos = input_ids.index(think_token_id)
        end_masking_pos = think_start_pos + 1
    except ValueError:
        end_masking_pos = 0

    labels = [IGNORE_TOKEN_ID] * end_masking_pos + input_ids[end_masking_pos:]
    
    mask = False

    if mask:
        labels = mask_step_numbers(tokenizer, prompt_text, input_ids, labels)
        words_to_mask = [
            "Wait", "Alternatively", "But", "First", "Second", "Third",
            "first", "second", "third", "Then", "So", "Therefore", "Similarly", "Let", "Now",
            "Đầu tiên", "Tiếp theo", "Sau đó", "Vậy", "Do đó", "Như vậy", "Cuối cùng",
        ]

        labels = mask_words_after_double_newline(
            tokenizer,
            input_ids,
            labels,
            words_to_mask,
            mask_ratio=0.30,
        )

    return {
        "input_ids": input_ids,
        # "attention_mask": tokenized["attention_mask"],
        "labels": labels,
    }


def debug_first_example(dataset, tokenizer):
    first = dataset[0]
    supervised_ids = [token_id for token_id in first["labels"] if token_id != IGNORE_TOKEN_ID]
    print("first_input_tokens", len(first["input_ids"]))
    print("first_supervised_tokens", len(supervised_ids))
    print("first_target_decode")
    print(tokenizer.decode(supervised_ids, skip_special_tokens=False))


@torch.inference_mode()
def generate_response(query, tokenizer, model, max_new_tokens=512):
    messages = make_prompt_template(query, boxed_force=False)
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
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
    )
    return tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=True).strip()


def print_overfit_generations(model, tokenizer, dataset):
    model.eval()
    for index, example in enumerate(dataset):
        query = get_field(example, "query", "query_vi")
        target = get_field(example, "response", "response_vi")
        prediction = generate_response(query, tokenizer, model)
        print({
            "index": index,
            "target": target,
            "prediction": prediction,
        })


def main():
    random.seed(SEED)
    set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE_PATH)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="cuda" if torch.cuda.is_available() else None,
        cache_dir=MODEL_CACHE_PATH,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.use_cache = False

    if torch.cuda.is_available():
        model.gradient_checkpointing_enable()

    lora_cfg = LoraTrainConfig()
    lora_config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        target_modules=lora_cfg.target_modules,
        lora_dropout=lora_cfg.lora_dropout,
        bias=lora_cfg.bias,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=DATA_FILE, split="train")
    dataset = dataset.select(range(min(NUM_SAMPLES, len(dataset))))
    tokenized_dataset = dataset.map(
        lambda example: format_example(example, tokenizer, mask=True),
        remove_columns=dataset.column_names,
    )
    debug_first_example(tokenized_dataset, tokenizer)

    cfg = TrainConfig()
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=torch.cuda.is_available(),
        optim="adamw_torch",
        eval_strategy="no",
        save_strategy="no",
        logging_steps=cfg.logging_steps,
        report_to="none",
        warmup_ratio=cfg.warmup_ratio,
        label_names=["labels"],
        dataloader_num_workers=0,
        remove_unused_columns=False,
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
        train_dataset=tokenized_dataset,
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
    print_overfit_generations(model, tokenizer, dataset)

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Demo training complete. Model saved at: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
