import json

# 读取acid文件
with open('assets/evaluation_index/acid_extra.json', 'r') as f:
    acid_data = json.load(f)

# 转换成re10k格式
re10k_format = {}
for scene_id, scene_data in acid_data.items():
    # 跳过null的场景
    if scene_data is not None:
        # 每个场景变成一个数组，里面放一个对象
        re10k_format[scene_id] = [{
            "context": scene_data['context'],
            "target": scene_data['target']
        }]

# 保存新文件
with open('assets/evaluation_index/acid_test.json', 'w') as f:
    json.dump(re10k_format, f, indent=2)

print(f"转换完成！")
print(f"原始场景数: {len(acid_data)}")
print(f"有效场景数: {len(re10k_format)}")
print(f"保存到: assets/evaluation_index/acid_test.json")