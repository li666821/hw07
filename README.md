# 胸部X光肺炎影像二分类实战（HW07）

## 目录结构

```
hw07/
├── chest_xray/           # 数据集目录
│   ├── train/            # 训练集
│   │   ├── NORMAL/       # 正常胸片
│   │   └── PNEUMONIA/    # 肺炎胸片
│   ├── test/             # 测试集
│   └── val/              # 原始验证集（已忽略）
├── train_pneumonia.py    # 训练脚本
├── best_model.h5         # 训练好的模型
├── training_curves.png   # 训练/验证曲线
├── confusion_matrix.png  # 混淆矩阵
├── results.txt           # 实验结果汇总
├── 实验报告_胸部X光肺炎检测.md   # 实验报告
├── 实验报告_胸部X光肺炎检测.pdf   # 实验报告PDF
├── requirements.txt      # 依赖包列表
└── README.md             # 项目说明
```

## 运行方式

### 环境要求
- Python 3.12+
- 安装依赖：
```bash
pip install -r requirements.txt
```

### 数据集获取
数据集已预先放置在 `chest_xray/` 目录下：
- 来源：Kaggle Chest X-Ray Images (Pneumonia)
- 包含：5216张训练图、624张测试图

### 一键运行
```bash
python train_pneumonia.py
```

### 输出文件
运行后将生成：
- `best_model.h5` - 最佳模型
- `training_curves.png` - 训练曲线
- `confusion_matrix.png` - 混淆矩阵
- `results.txt` - 评估指标

## 最终测试集指标

| 指标 | 值 |
|------|------|
| Accuracy | 77.56% |
| Precision | 74.04% |
| Recall | 98.72% |
| F1 Score | 84.62% |

## 模型结构

```
输入层 (150×150×3)
    ↓
Conv2D(32, 3×3) → MaxPooling2D(2×2)
    ↓
Conv2D(64, 3×3) → MaxPooling2D(2×2)
    ↓
Conv2D(128, 3×3) → MaxPooling2D(2×2)
    ↓
Conv2D(128, 3×3) → MaxPooling2D(2×2)
    ↓
Flatten() → Dropout(0.5) → Dense(512) → Dense(1, sigmoid)
```

## 超参数设置

| 参数 | 值 |
|------|------|
| 学习率 | Adam默认 |
| Batch Size | 32 |
| Epochs | 10 |
| 损失函数 | Binary Crossentropy |
| 优化器 | Adam |

## 实验结论

基于CNN的胸部X光肺炎检测模型取得了良好的分类效果，特别是在召回率指标上表现优秀（98.72%），适合作为医疗辅助诊断工具。数据增强策略有效提升了模型的泛化能力。