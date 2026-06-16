import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_NAME = "NlpHUST/gpt2-vietnamese"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DEFAULT_ADAPTER_PATH = os.path.join(SCRIPT_DIR, "gpt2-vietnamese-overfit-demo")
MAX_INPUT_LENGTH = 1024


def make_prompt(query: str) -> str:
    system_content = (
        "Bạn là một trợ lý hữu ích và an toàn. "
        "Bạn là chuyên gia về toán học và giải tích. "
        "Hãy suy nghĩ bài toán từng bước và đặt đáp án cuối cùng sau cụm 'Đáp án là:'. "
        "Đáp án cuối cùng chỉ nên chứa kết quả, không kèm giải thích hoặc đơn vị, trừ khi đề bài yêu cầu cụ thể."
    )

    return (
        "Vai trò:\n"
        f"{system_content}\n"
        "Câu hỏi:\n"
        f"{query.strip()}\n"
        "Lời giải:\n"
    )


def setup_tokenizer(adapter_path: str = DEFAULT_ADAPTER_PATH):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    if tokenizer.eos_token is None:
        base_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
        tokenizer.eos_token = base_tokenizer.eos_token

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"
    return tokenizer


def sync_model_special_tokens(model, tokenizer):
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id


def load_model(adapter_path: str = DEFAULT_ADAPTER_PATH, merge_lora: bool = False):
    tokenizer = setup_tokenizer(adapter_path)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    base_model.resize_token_embeddings(len(tokenizer))
    sync_model_special_tokens(base_model, tokenizer)

    model = PeftModel.from_pretrained(base_model, adapter_path)
    if merge_lora:
        model = model.merge_and_unload()

    sync_model_special_tokens(model, tokenizer)
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def generate_answer(
    query: str,
    tokenizer,
    model,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = False,
) -> str:
    prompt = make_prompt(query)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
        add_special_tokens=False,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_length = inputs["input_ids"].shape[1]

    generate_kwargs = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": 1.05,
    }
    if do_sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p

    output_ids = model.generate(**generate_kwargs)
    generated_ids = output_ids[0, prompt_length:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def infer(
    question: str,
    adapter_path: str = DEFAULT_ADAPTER_PATH,
    tokenizer=None,
    model=None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = False,
    merge_lora: bool = False,
):
    if tokenizer is None or model is None:
        tokenizer, model = load_model(adapter_path=adapter_path, merge_lora=merge_lora)

    answer = generate_answer(
        question,
        tokenizer,
        model,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
    )
    return answer, tokenizer, model


# Notebook usage:
# from gpt2_vietnamese_sft.inference import load_model, infer
# tokenizer, model = load_model()
# answer, tokenizer, model = infer("Câu hỏi của bạn", tokenizer=tokenizer, model=model)
# print(answer)
