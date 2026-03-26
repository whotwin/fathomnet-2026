# Plan: CLIP 辅助半监督深海生物目标检测

## Context

FathomNet 2026 是一个深海生物多标签目标检测比赛：
- 训练集 6463 张图，22225 个标注，32 类
- 测试集 1425 张图，无标注
- **训练集存在大量漏标**（部分物种未被框出），属于典型的 partial labeling / 半监督问题
- 当前项目：数据下载完备，ML 模型层完全空白

用户希望使用多模态骨干网络（CLIP）来辅助这一半监督学习任务。

---

## 一、核心思路：CLIP 如何辅助

### 1.1 CLIP 能做什么

CLIP (Contrastive Language-Image Pre-Training) 预训练于 4 亿图文对，具有强大的**零样本分类**和**视觉语言对齐**能力。它包含两个编码器：

- **图像编码器** (ViT)：将图片 patch 编码为视觉特征
- **文本编码器** (CLIP Text)：将类别文本（"a photo of a jellyfish"）编码为语义向量

两个编码器的输出在同一向量空间中，可通过余弦相似度做零样本分类。

### 1.2 辅助方式（从易到难）

| 方案 | 描述 | 难度 | 适合阶段 |
|------|------|------|----------|
| **A. 伪标签筛选** | 用训练好的检测器在测试图上预测，再拿 CLIP 对每个检测框裁剪图做类别验证，过滤假阳性 | 中 | 后期 |
| **B. CLIP 特征注入检测器** | 用 CLIP 视觉编码器替换检测器 backbone，将文本嵌入作为类别先验注入注意力 | 高 | 中期 |
| **C. 弱监督定位（WSD）** | 用 CLIP 在整图层面做多标签预测，获取"图中有什么"的弱标签，辅助检测器训练 | 低 | 初期 |
| **D. 类别相似度正则** | 用 CLIP 文本嵌入计算类别间相似度，作为检测头输出的辅助损失，防止类别混淆 | 中 | 中期 |

**推荐路径**：先做 **方案 C（弱监督筛选）** + **方案 A（伪标签后验）**，后期可升级到方案 B。

### 1.3 训练集漏标问题的应对

训练集只有 6,463 张图，漏标意味着：
- 传统监督训练：模型学到的"正样本"只是部分物种
- CLIP 可以帮助**发现漏标的正样本**：在整图层面用 CLIP 判断"图中有没有 jelly"，如果 CLIP 认为有但训练集没标，就作为伪正样本加入训练

---

## 二、技术方案详细设计

### 2.1 依赖安装（requirements.txt 新增）

```
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.30.0
open-clip-torch>=2.20.0
timm>=0.9.0
pycocotools>=2.0.0
albumentations>=1.3.0
Pillow>=9.0.0
opencv-python>=4.7.0
scipy>=1.10.0
einops>=0.7.0
```

### 2.2 模型选型

**检测器**：RT-DETR（via `transformers`）
- 端到端 Transformer 检测器，无需 NMS 后处理
- 天然支持多标签输出
- 可用 `transformers.AutoModelForRTDetr` 加载，backbone 可替换

**替代方案**：Deformable DETR 或 YOLOv8（ultralytics）

**CLIP 模型**：OpenCLIP (`open_clip_torch`)
- 支持更多预训练数据集（LAION-2B 等）
- ViT-L/14 清晰度下效果最佳
- 提供 `create_model_and_transforms()` API

### 2.3 CLIP 弱监督伪标签生成流程

```
for each 训练图片:
    1. 用 CLIP 图像编码器提取整图特征
    2. 对 32 个类别文本 ["a photo of a {class}"] 提取文本特征
    3. 计算余弦相似度 → 32 维向量 (0~1 置信度)
    4. 阈值过滤：score > τ 的类别 → 弱标签（可能存在但未标注）
    5. 对弱标签类别：
        - 如果原 bbox 中没有该类别 → 新增伪标注框
        - 如果原 bbox 中已有 → 提高 loss 权重
```

### 2.4 项目文件结构（待创建）

```
src/
├── data/
│   ├── coco_dataset.py      # PyTorch Dataset，COCO 格式加载 + CLIP 弱标签附加
│   ├── transforms.py        # 训练/推理时的图像增强
│   └── collate.py           # Batch 整理函数
├── models/
│   ├── detr_model.py        # RT-DETR 检测器封装
│   ├── clip_model.py        # CLIP 模型加载 + 图像/文本编码
│   └── fusion.py            # CLIP 特征如何与检测器结合（可选）
├── training/
│   ├── train.py             # 主训练循环
│   ├── losses.py            # 检测损失 + CLIP 类别正则损失
│   ├── optimizer.py         # AdamW + 余弦退火调度
│   └── semi_supervised.py   # 弱标签生成 + CLIP 辅助训练逻辑
├── evaluation/
│   └── evaluate.py          # COCO mAP 计算
├── inference/
│   └── predict.py           # 测试集推理 + CLIP 后验过滤 + 提交文件生成
└── utils/
    └── config.py            # YAML 配置管理
configs/
└── detr_clip.yaml           # 超参数配置
main.py                       # 训练入口（重写现有 stub）
```

### 2.5 分阶段实施计划

#### 阶段一：环境搭建 + 基础检测器（1~2 天）
- 安装所有依赖
- 实现 `coco_dataset.py`（PyTorch Dataset，支持 COCO 格式）
- 用 RT-DETR + COCO 预训练权重**纯监督训练**作为 baseline
- 验证训练收敛、mAP 可达合理水平

#### 阶段二：CLIP 弱标签生成（1~2 天）
- 加载 OpenCLIP ViT-L/14
- 对训练集 6463 张图提取 CLIP 图像特征
- 计算 32 类文本-图像相似度
- 生成弱标签 JSON（哪些类别可能被漏标）
- 可视化验证 CLIP 判断是否合理

#### 阶段三：CLIP 辅助训练（2~3 天）
- 在检测器训练中加入 CLIP 弱标签样本
- 可选：CLIP 特征注入 backbone（方案 B）或类别相似度正则（方案 D）
- 对比实验：纯监督 vs +CLIP 弱标签

#### 阶段四：推理 + 提交（1 天）
- 在测试集上推理
- 用 CLIP 对检测结果做后验过滤（方案 A）
- 生成符合提交格式的 CSV

---

## 三、CLIP 使用方式总结

### 3.1 如何知道 CLIP 怎么用

**文档资源**：
1. OpenCLIP 官方文档：https://github.com/mlfoundations/open_clip
2. transformers CLIP：https://huggingface.co/docs/transformers/en/model_doc/clip
3. CLIP 论文：Learning Transferable Visual Models From Natural Language Supervision (Radford et al., 2021)

**核心 API 示例**（OpenCLIP）：

```python
import open_clip
import torch

# 加载模型
model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')
tokenizer = open_clip.get_tokenizer('ViT-L-14')

# 图像编码
image = preprocess(Image.open("img.png")).unsqueeze(0)
with torch.no_grad():
    image_features = model.encode_image(image)

# 文本编码
texts = ["a photo of a jelly", "a photo of a crab", "a photo of an urchin"]
text = tokenizer(texts)
with torch.no_grad():
    text_features = model.encode_text(text)

# 余弦相似度 → 分类置信度
image_features /= image_features.norm(dim=-1, keepdim=True)
text_features /= text_features.norm(dim=-1, keepdim=True)
probs = (image_features @ text_features.T).softmax(dim=-1)

print("类别置信度:", probs[0].tolist())  # 32 维向量
```

### 3.2 如何将 CLIP 用于半监督

**零样本多标签分类**：
```python
# 对每张图计算 32 类置信度
for img_path in tqdm(image_list):
    img = preprocess(Image.open(img_path)).unsqueeze(0)
    with torch.no_grad():
        feat = model.encode_image(img)
        feat /= feat.norm()

    scores = []
    for cat in categories:
        text = tokenizer(f"a photo of a {cat}")
        text_feat = model.encode_text(text)
        text_feat /= text_feat.norm()
        sim = (feat @ text_feat.T).item()
        scores.append(sim)

    # score > 0.3 → 弱标签
    weak_labels = [cat for cat, s in zip(categories, scores) if s > 0.3]
```

---

## 四、待确认问题

1. **GPU 情况**：是否有 NVIDIA GPU？显存多大？（决定 batch size 和模型大小）
2. **Kaggle 提交格式**：CSV 列名和坐标单位具体是什么？
3. **评估指标确认**：COCO mAP IoU 0.5:0.95 还是其他？

---

## Verification

执行计划后验证方式：
1. `python main.py --config configs/detr_clip.yaml` 能正常启动训练
2. COCO mAP 在验证集上从 baseline 开始逐步提升
3. `python src/inference/predict.py` 生成符合格式的提交 CSV
