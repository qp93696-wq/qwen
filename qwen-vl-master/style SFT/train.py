import torch
from datasets import Dataset
from modelscope import AutoTokenizer
from modelscope import Qwen2_5_VLForConditionalGeneration
from swanlab.integration.transformers import SwanLabCallback
from peft import LoraConfig, TaskType, get_peft_model
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
import swanlab
import json
import os

# 模型配置（多模态模型）
MODEL_NAME = "qwen/Qwen2.5-VL-3B-Instruct"

# 数据预处理函数（自回归 LM）
def process_func(example, max_length=3072):  # 增加max_length以处理更长文本
    text = example["text"]
    input_ids = tokenizer.encode(text, add_special_tokens=True)
    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
    labels = input_ids.copy()
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor([1]*len(input_ids), dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }

def predict(text, model):
    """纯文本生成"""
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    inputs = inputs.to("cuda")
    
    # 生成输出
    generated_ids = model.generate(
        **inputs, 
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    
    # 解码生成的内容（仅保留新增tokens，去除提示回显）
    prompt_len = inputs.input_ids.shape[1]
    only_gen = generated_ids[0][prompt_len:]
    generated_text = tokenizer.decode(only_gen, skip_special_tokens=True)
    return generated_text

# 使用本地模型目录
print("正在加载本地模型...")
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, ".."))
model_dir = os.path.join(repo_root, "model")  # 使用相对路径指向model目录

tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
# 确保有pad_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_dir,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
model.enable_input_require_grads()  # 梯度检查点
model.config.pad_token_id = tokenizer.pad_token_id
model.config.eos_token_id = tokenizer.eos_token_id

# 读取数据集
dataset_path = os.path.join(script_dir, "datasets", "dataset.json")
with open(dataset_path, "r", encoding="utf-8") as f:
    data = json.load(f)
    train_data = data[:-4]  # 保留最后4个作为测试
    test_data = data[-4:]

# 保存训练和测试数据
train_json_path = os.path.join(script_dir, "datasets", "train.json")
test_json_path = os.path.join(script_dir, "datasets", "test.json")

with open(train_json_path, "w", encoding="utf-8") as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with open(test_json_path, "w", encoding="utf-8") as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

dataset = Dataset.from_list(train_data)
train_dataset = dataset.map(process_func, remove_columns=dataset.column_names)

# LoRA 配置
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
)

peft_model = get_peft_model(model, config)

# 训练参数
args = TrainingArguments(
    output_dir=os.path.join(script_dir, "output"),  # 使用当前目录下的output文件夹
    per_device_train_batch_size=1,  # 减少batch size以节省内存
    gradient_accumulation_steps=8,  # 增加梯度累积步数
    logging_steps=10,
    logging_first_step=5,
    num_train_epochs=3,  # 增加训练轮数以充分利用100万字数据
    save_steps=100,  # 减少保存频率
    learning_rate=1e-4,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
    prediction_loss_only=True,
    remove_unused_columns=False,
    dataloader_pin_memory=False,  # 禁用pin_memory以节省内存
    save_total_limit=3,  # 只保留最新的3个checkpoint
)

# 设置SwanLab回调
swanlab_callback = SwanLabCallback(
    project="Qwen-Text-Pretrain",
    experiment_name="qwen-text-pretrain-32",
    config={
        "model": "qwen-2.5-3b",
        "dataset": "styledsft",
        "task": "text_pretraining",
        "train_data_number": len(train_data),
        "lora_rank": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
    },
)

# 配置数据整理器（纯文本预训练）
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=peft_model,
    args=args,
    train_dataset=train_dataset,
    data_collator=data_collator,
    callbacks=[swanlab_callback],
)

# 开启模型训练
print("开始纯文本预训练...")
trainer.train()

swanlab.finish()
