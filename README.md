# FathomNet 2026

## 比赛简介

[FathomNet](https://fathomnet.org/) 是一个由 MBARI（蒙特利湾水族馆研究所）和 IFCA 联合构建的深海生物图像数据集。该数据集来源于 ROV（遥控潜水器）拍摄的深海影像，并经过专家标注。

**FathomNet 2026** 是该数据集在 Kaggle 上的年度竞赛，目标是让参赛模型根据给定的水下图像，检测并识别图像中出现的生物物种。

## 任务描述

本比赛是一个 **多标签目标检测（Multi-Label Object Detection）** 任务：

- 输入：深海水下图像（ROV 拍摄）
- 输出：图像中出现的生物物种及其位置（边界框）
- 每张图像可能包含 **多种** 生物（多标签）

## 数据集说明

### 训练集 (`train_dataset.json`)
- **图片数量**：6463 张
- **标注数量**：22225 个
- **物种类别**：32 种深海生物

### 测试集 (`test_dataset.json`)
- **图片数量**：1425 张（无标注，需提交预测结果）

### 32 个物种类别

| ID | 英文名 | 中文名 |
|----|--------|--------|
| 1 | amphipod | 端足类 |
| 2 | anemone | 海葵 |
| 3 | barnacle | 藤壶 |
| 4 | benthic worm | 底栖蠕虫 |
| 5 | bivalve | 双壳类 |
| 6 | black coral | 黑珊瑚 |
| 7 | bony fish | 硬骨鱼 |
| 8 | brittle star | 脆星 |
| 9 | calycophoran siphonophore | 杯水母 |
| 10 | chiton | 石鳖 |
| 11 | crab | 螃蟹 |
| 13 | feather star | 羽星 |
| 15 | hydroid | 水螅 |
| 17 | isopod | 等足类 |
| 19 | jelly | 水母 |
| 20 | larvacean | 尾虫 |
| 22 | octopus | 章鱼 |
| 24 | physonect siphonophore | 银币水母 |
| 25 | pyrosome | 火体虫 |
| 26 | sea cucumber | 海参 |
| 27 | sea fan | 海扇 |
| 28 | sea pen | 海笔 |
| 29 | sea slug | 海蛞蝓 |
| 30 | sea snail | 海螺 |
| 32 | sea squirt | 海鞘 |
| 33 | sea star | 海星 |
| 35 | shrimp | 虾 |
| 36 | soft coral | 软珊瑚 |
| 37 | sponge | 海绵 |
| 38 | squat lobster | 蹲龙虾 |
| 40 | stony coral | 石珊瑚 |
| 41 | urchin | 海胆 |

## 评估指标

比赛使用 **COCO 风格的目标检测 mAP（mean Average Precision）** 作为主要评估指标，IoU 阈值取 0.5:0.95 的平均值。

## 提交格式

提交文件为 CSV 格式，包含以下列：
- `Id`：图片文件名
- `Category`：预测的类别 ID
- `Confidence`：置信度（0~1）
- `X, Y, Width, Height`：边界框坐标（归一化到 [0,1] 或以像素为单位）

## 项目文件说明

```
fathomnet-2026/
├── train_dataset.json      # 训练集标注（COCO 格式）
├── test_dataset.json       # 测试集图片列表（COCO 格式）
├── images/                 # 训练集图片
├── test_images/            # 测试集图片
├── download.py             # 图片下载脚本
├── verify_and_redownload.py # 验证并补下载缺失图片
├── check_missing.py        # 检查 ID 连续性和缺失文件
└── main.py                 # 模型训练脚本（待实现）
```

## 数据下载

```bash
# 下载训练集图片
python download.py train_dataset.json --image-dir images

# 验证并重新下载缺失图片
python verify_and_redownload.py train_dataset.json --image-dir images

# 检查缺失文件
python check_missing.py train_dataset.json --image-dir images
```
