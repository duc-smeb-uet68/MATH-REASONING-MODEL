# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Tổng quan dự án

Pipeline fine-tuning LLM cho bài toán giải tích (calculus) sử dụng mô hình Qwen3-1.7B. Quy trình gồm 2 giai đoạn: SFT (Supervised Fine-Tuning) với LoRA, sau đó GRPO (Group Relative Policy Optimization) để cải thiện khả năng suy luận.

## Lệnh thường dùng

### Xây dựng dữ liệu
```bash
python build_data.py          # Thu thập và lọc dữ liệu từ HuggingFace
python filter_calculus.py     # Lọc riêng bài toán giải tích (keyword hoặc AI classifier)
python split_data.py          # Chia train/val/test (tỉ lệ trong config.yml)
```

### Huấn luyện
```bash
python train_sft.py           # Giai đoạn 1: SFT với LoRA
python train_grpo.py          # Giai đoạn 2: GRPO (yêu cầu SFT model đã huấn luyện)
sbatch train_slurm.sh train_sft.py   # Chạy trên cluster SLURM
```

### Đánh giá
```bash
python benchmark.py           # Chạy benchmark, kết quả lưu vào benchmark_results.csv
```

## Kiến trúc

### Pipeline huấn luyện 2 giai đoạn

**Giai đoạn SFT** (`train_sft.py`):
- Fine-tune Qwen3-1.7B bằng LoRA trên dữ liệu giải tích có chain-of-thought
- Sử dụng cơ chế masking labels đặc biệt: mask phần trước `<think>`, mask ngẫu nhiên số bước (`### Step N:`) và các từ chuyển tiếp (Wait, Alternatively, But...) để buộc mô hình học dự đoán cấu trúc suy luận
- `AccuracyEvalCallback` tự động lưu best model dựa trên accuracy thực tế (generate + so sánh kết quả), tie-break bằng avg token count

**Giai đoạn GRPO** (`train_grpo.py`):
- Load LoRA adapter từ SFT (`lora.sft_model_path` trong `grpo_config.yml`)
- Sử dụng `GRPOTrainer` từ thư viện `trl` với vLLM backend
- Hệ thống reward có thể cấu hình trong `grpo_config.yml`, bao gồm: `accuracy`, `format`, `reasoning_steps`, `cosine`, `cosine_word`, `repetition_penalty`, `formula`, `length`
- `RewardsEvalCallback` lưu top-k model theo reward trung bình

### Hệ thống Reward (`reward.py`)

Registry-based: mỗi hàm reward được đăng ký trong `REWARD_FUNCS_REGISTRY` (dict name → function). Config `grpo_config.yml` chỉ định tên reward và trọng số. Các hàm reward quan trọng:
- `cosine_word`: scale reward theo số "thinking words" (Wait, Alternatively, But) thay vì độ dài ký tự — khuyến khích suy luận ngắn gọn nhưng đủ backtracking
- `repetition_penalty`: phạt n-gram lặp lại (theo paper Demystify Long CoT)
- `len_reward`: theo kỹ thuật từ Kimi 1.5 tech report

### Masking (`mask.py`)

Hai kỹ thuật masking trong SFT:
- `mask_step_numbers`: giữ ngẫu nhiên 1 bước `### Step N:`, mask số thứ tự các bước còn lại — buộc mô hình tự sinh số bước
- `mask_words_after_double_newline`: mask ngẫu nhiên 30% các từ chuyển tiếp — buộc mô hình học pattern suy luận

### Định dạng dữ liệu

Mỗi mẫu gồm: `problem`, `think` (chain-of-thought), `response` (lời giải có `\boxed{}`), `answer`, `boxed_force`. Prompt template trong `utils.py → make_prompt_template()` sử dụng cặp thẻ `<think>`/`</think>` của Qwen3 cho phần suy luận nội bộ.

Solution được format lại thành `### Step N:` bởi `filter.py → process_mcq()`. Đáp án cuối cùng phải nằm trong `\boxed{}`.

### So sánh đáp án (`utils.py`)

`is_answer_equal()` xử lý nhiều trường hợp: normalize `\text{}`, chuẩn hóa "does not exist" → "dne", trích xuất giá trị choice (A/B/C/D) từ câu hỏi, so sánh biểu thức LaTeX bằng `math_verify` + `latex2sympy2_extended`.

### Cấu hình (`config.py`, `config.yml`, `grpo_config.yml`)

- `config.py`: load cả 2 file YAML, định nghĩa path chung (`MODEL_CACHE_PATH`, `INSTRUCTION_DATA_PATH`)
- `config.yml`: cấu hình SFT (model, training hyperparams, LoRA, dataset split ratios)
- `grpo_config.yml`: cấu hình GRPO (vLLM, reward functions + weights, cosine scaling params)

## Lưu ý kỹ thuật

- Model cache tại `./hf_cache/model`, data cache tại `./hf_cache/data`
- Tokenizer sử dụng `padding_side='left'` (bắt buộc cho batch generation với causal LM)
- GRPO yêu cầu SFT model đã huấn luyện — path chỉ định qua `lora.sft_model_path`
- `generate_answers.py` có 2 chế độ: `generate_answers` (greedy) và `generate_answers_budget_forcing` (tự thêm "Wait" khi gặp `</think>` sớm, cho phép mô hình suy luận thêm)
- `sft_loss.py → compute_threshold_loss`: custom loss với cosine weight scheduling (token ở cuối phần think được weight cao hơn) và loss threshold filtering
- `check_answer.py` sử dụng model Vicuna-7B để kiểm tra tương đương đáp án qua prompt engineering
- `filter_calculus.py` hỗ trợ 3 loại classifier: `KeywordClassifier`, `LocalModelClassifier`, `HybridClassifier`

## Chương trình `train.py`

`train.py` là script độc lập để fine-tune `NlpHUST/gpt2-vietnamese` bằng `trl.SFTTrainer` và LoRA. Script này không dùng pipeline SFT/GRPO chính của Qwen3 trong `train_sft.py` và `train_grpo.py`.

### Mục đích

- Fine-tune model `NlpHUST/gpt2-vietnamese` trên dữ liệu tiếng Việt trong `dataset/train.json`.
- Dùng tập validation tại `dataset/valid.json`.
- Chuyển dữ liệu sang conversational format cho TRL:
  - `user.content = query_vi`
  - `assistant.content = response_vi`
- Dùng `clone_chat_template()` để clone chat template từ `Qwen/Qwen3-0.6B`, vì tokenizer của `NlpHUST/gpt2-vietnamese` không có `chat_template`.
- Dùng LoRA từ PEFT thay vì full fine-tuning.

### Lệnh chạy

Trên Windows nên bật UTF-8 mode trước khi import `trl`, vì `trl` đọc các file `.jinja` chat template bằng encoding mặc định của Python:

```powershell
$env:PYTHONUTF8="1"
python train.py
```

Hoặc chạy một dòng:

```powershell
$env:PYTHONUTF8="1"; python train.py
```

Nếu muốn đặt vĩnh viễn cho user Windows:

```powershell
setx PYTHONUTF8 1
```

Sau đó mở terminal mới và chạy:

```powershell
python train.py
```

### Thư viện cần cài

```bash
pip install torch transformers datasets trl peft tensorboard accelerate
```

Nếu dùng CUDA, cài `torch` theo đúng CUDA version trước, ví dụ CUDA 12.1:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets trl peft tensorboard accelerate
```

Nếu gặp lỗi version với `SFTConfig`, `SFTTrainer`, `clone_chat_template`, hoặc `assistant_only_loss`, nâng các thư viện liên quan:

```bash
pip install -U trl transformers peft accelerate datasets
```

### Cấu hình chính

- Model: `NlpHUST/gpt2-vietnamese`
- Chat template source: `Qwen/Qwen3-0.6B`
- Output: `./gpt2-vietnamese-sft-trainer-lora`
- Model cache: `./hf_cache/model`
- Max length: `1024`
- Epochs: `5`
- Batch train/eval: `8`
- Gradient accumulation: `4`
- Learning rate: `2e-4`
- Logging backend: TensorBoard
- Best model metric: `eval_loss`

### LoRA cho GPT-2 Vietnamese

`NlpHUST/gpt2-vietnamese` dùng kiến trúc kiểu GPT-2, nên LoRA target module là `c_attn` và cần `fan_in_fan_out=True` cho Conv1D layer:

```python
LoraConfig(
    r=128,
    lora_alpha=256,
    lora_dropout=0.05,
    target_modules=["c_attn"],
    fan_in_fan_out=True,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
```

### Lưu ý khi chỉnh sửa `train.py`

- Giữ script trong một file duy nhất nếu mục tiêu vẫn là bản demo/standalone cho GPT-2 Vietnamese.
- Không đổi dataset fields sang schema Qwen chính của dự án; script này dùng `query_vi` và `response_vi`.
- Không bỏ `clone_chat_template()`, vì tokenizer gốc không có chat template.
- Giữ `assistant_only_loss=True` để chỉ train loss trên phần assistant response.
- Không bật `packing=True` nếu muốn giữ ranh giới hội thoại rõ ràng; nếu bật packing, kiểm tra tương thích với `assistant_only_loss` và chat template của version `trl` đang dùng.
- Giữ `padding_side="left"` cho tokenizer khi dùng causal LM và batch generation/evaluation.
- Trên Windows, lỗi `UnicodeDecodeError: 'charmap' codec can't decode ...` khi import `trl` thường được xử lý bằng `PYTHONUTF8=1`, không phải lỗi logic trong `train.py`.
