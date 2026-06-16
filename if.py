import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_NAME = "NlpHUST/gpt2-vietnamese"
ADAPTER_DIR = "./gpt2-vietnamese-sft-trainer-lora"
MODEL_CACHE_DIR = "./hf_cache/model"
DEFAULT_MAX_NEW_TOKENS = 512
SAFE_EOS_ID = 50256


def load_model_and_tokenizer(adapter_dir):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, cache_dir=MODEL_CACHE_DIR)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = SAFE_EOS_ID

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        cache_dir=MODEL_CACHE_DIR,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.bos_token_id = tokenizer.bos_token_id

    if not torch.cuda.is_available():
        model.to("cpu")

    return model, tokenizer


def build_prompt(tokenizer, query):
    messages = [{"role": "user", "content": query.strip()}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_answer(model, tokenizer, query, max_new_tokens, temperature, top_p):
    prompt = build_prompt(tokenizer, query)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def parse_args():
    parser = argparse.ArgumentParser(description="Inference for GPT-2 Vietnamese SFT LoRA model.")
    parser.add_argument("--adapter-dir", default=ADAPTER_DIR, help="Path to trained LoRA adapter directory.")
    parser.add_argument("--query", help="Input question. If omitted, interactive mode is used.")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    return parser.parse_args()


def main():
    args = parse_args()
    model, tokenizer = load_model_and_tokenizer(args.adapter_dir)

    if args.query:
        print(generate_answer(model, tokenizer, args.query, args.max_new_tokens, args.temperature, args.top_p))
        return

    print("Nhập câu hỏi, hoặc gõ 'exit' để thoát.")
    while True:
        query = input("Query: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        answer = generate_answer(model, tokenizer, query, args.max_new_tokens, args.temperature, args.top_p)
        print(f"Answer: {answer}\n")


if __name__ == "__main__":
    main()
