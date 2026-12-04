
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "models/base/Qwen3-0.6B"

# 1. 加载分词器
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# 2. 加载模型
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True
).to("cuda")

model.eval()

# 3. 构建密评问题
messages = [
    {
        "role": "system",
        "content": "你是商用密码应用安全性评估辅助助手。"
    },
    {
        "role": "user",
        "content": "请介绍SM2、SM3和SM4算法的区别。"
    }
]

# 4. 构建模型输入
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

inputs = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False
).to("cuda")

# 5. 模型推理
torch.cuda.reset_peak_memory_stats()

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False
    )

# 6. 解码模型回答
answer = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print("模型回答：")
print(answer)

print(
    "峰值显存：",
    round(torch.cuda.max_memory_allocated() / 1024**2, 2),
    "MiB"
)

assert answer.strip(), "模型输出为空"

print("P0-09: PASS")
