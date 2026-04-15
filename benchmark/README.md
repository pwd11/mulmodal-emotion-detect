# Benchmark (4-Modality Stacking)

这个目录是新的 baseline benchmark。

## 思路
- 将四个模态统一转成二维图并 resize 到同一尺寸
- 按通道堆叠为 `4 x H x W`
- 用经典视觉骨干网络做 7 类分类

通道定义：
1. ECG map（phys[0]）
2. EDA map（phys[1]）
3. FEA map（`18x512` resize）
4. FRAME gray map（frame RGB 求均值）

## 支持模型
- `resnet18`
- `densenet121`
- `efficientnet_b0`
- `vit_b_16`
- `vmamba_tiny/small/base`（可选，需要 `timm`）

## 运行
在 `myProject` 目录执行：

```bash
python3 benchmark/train_benchmark.py \
  --models resnet18 densenet121 efficientnet_b0 vit_b_16 \
  --epochs 10 \
  --batch-size 32 \
  --img-size 224
```

结果保存到：
- `benchmark/checkpoints/*.pth`
- `benchmark/results.csv`
