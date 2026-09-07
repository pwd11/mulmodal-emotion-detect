# mulmodal-emotion-detect

基于 mmWave（生理信号）与相机（视觉）等多模态数据的情感识别研究与实验代码。适合做多模态特征融合、分类器训练与基线对比的快速原型与复现。

## 特性
- 支持四模态（ECG、EDA、FEA、Frame）数据按通道堆叠进行分类训练。
- 提供数据加载器、训练/测试流程与基准（benchmark）脚本。
- 可通过配置文件（config/config.json）调整训练超参与数据划分。

## 目录结构（简要）
- config/             配置文件（config/config.json）
- benchmark/          基准模型训练脚本与说明（4-modality stacking）
- trains/             训练器和模型组织（ATIO、singleTask 等）
- utils/              工具函数（GPU 指派、随机种子等）
- trains/*/           模型与子模块（singleTask、subNets、utils）
- data_loader.py      数据集与 DataLoader 实现（MMDataLoader）
- run.py              训练/测试入口逻辑（EMOE_run）
- train.py / test.py  （项目内可能的调用脚本）
- requirements.txt    Python 依赖

## 数据格式（emo_data）
data_root/
  <subject_name>/
    ex1/ ex2/ ex3/ ex4/
      ecg/<seg_id>/*.npy        （ECG map）
      eda/<seg_id>/*.npy        （EDA map）
      fea/<seg_id>/*.npy        （FEA 特征，脚本中会做转置）
      frame/<seg_id>/*.jpg      （帧图像）
- 数据加载器会在每个 seg_id 下寻找所有模态共有的样本 id（文件名不带扩展名），并构成样本列表。
- 支持按比例或按 subject 划分 train/valid/test（配置项：emo_split_ratio、emo_split_by_subject 等）。

## 配置
主要配置文件：config/config.json。通过 get_config(model_name, dataset_name, config_file) 加载并合并 model 与 dataset 参数（参见 config.py）。

重要参数示例：
- batch_size, learning_rate, frame_size, fea_dim, fea_len, num_classes, fusion_method 等。

