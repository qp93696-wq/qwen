import json
import os

# 获取当前脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))

# 输入 jsonl 文件
input_path = os.path.join(script_dir, "data", "raw_data.jsonl")
output_path = os.path.join(script_dir, "data", "data.json")

conversations_list = []

with open(input_path, "r", encoding="utf-8") as f:
    for idx, line in enumerate(f, start=1):
        if not line.strip():
            continue
        item = json.loads(line)

        convs = item.get("conversations", [])
        if len(convs) < 2:
            continue

        user_value = convs[0].get("value", "")
        # 提取图片路径
        start_tag = "<|vision_start|>"
        end_tag = "<|vision_end|>"
        image_path = ""
        if start_tag in user_value and end_tag in user_value:
            image_path = user_value.split(start_tag)[1].split(end_tag)[0].strip()

        caption = convs[1].get("value", "")

        # 生成新格式
        conversations_list.append({
            "id": f"identity_{idx}",
            "conversations": [
                {
                    "from": "user",
                    "value": f"请根据这张图片，模仿青春伤感文学作家江南的文风，写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，文字应有画面感和情绪层次，展现青春的迷茫与无奈，带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪: <|vision_start|>{image_path}<|vision_end|>"
                },
                {
                    "from": "assistant",
                    "value": caption
                }
            ]
        })

# 保存为 JSON
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(conversations_list, f, ensure_ascii=False, indent=2)

print(f"已转换 {len(conversations_list)} 条数据到 {output_path}")
