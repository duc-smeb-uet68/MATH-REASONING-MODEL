import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_CACHE_PATH = os.path.join(PROJECT_ROOT, "hf_cache", "model")
ADAPTER_DIR = os.path.join(PROJECT_ROOT, "gpt2_vietnamese_sft", "qwen3-1.7b-overfit-demo")
MAX_LENGTH = 4096


def make_prompt_template(user_prompt, boxed_force=False, add_system=True):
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
    return messages


def load_model(adapter_dir):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="cuda" if torch.cuda.is_available() else None,
        cache_dir=MODEL_CACHE_PATH,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def generate_response(query, tokenizer, model, max_new_tokens=512, boxed_force=False):
    messages = make_prompt_template(query, boxed_force=boxed_force)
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


def main():
    parser = argparse.ArgumentParser(description="Inference cho model đã train bằng gpt2_vietnamese_sft/demo.py")
    parser.add_argument("query", nargs="?", help="Câu hỏi cần suy luận")
    parser.add_argument("--adapter-dir", default=ADAPTER_DIR, help="Thư mục LoRA adapter đã train")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Số token tối đa sinh thêm")
    parser.add_argument("--boxed-force", action="store_true", help="Yêu cầu đáp án cuối cùng nằm trong \\boxed{}")
    args = parser.parse_args()

    query = args.query or input("Nhập câu hỏi: ").strip()
    tokenizer, model = load_model(args.adapter_dir)
    response = generate_response(
        query,
        tokenizer,
        model,
        max_new_tokens=args.max_new_tokens,
        boxed_force=args.boxed_force,
    )
    print(response)


if __name__ == "__main__":
    main()
