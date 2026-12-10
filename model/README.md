# 可选 NER 资源 / Optional NER assets

默认演示使用词典识别。接入 BERT + BiRNN 时，准备以下配套文件：

The default demo uses dictionary matching. For BERT + BiRNN, prepare matching resources:

| 路径 / Path | 内容 / Content |
| --- | --- |
| `model/chinese-roberta-wwm-ext/` | Tokenizer 与预训练编码器 / tokenizer and pretrained encoder |
| `model/best_roberta_rnn_model_ent_aug.pt` | 训练 checkpoint / trained checkpoint |
| `tmp_data/tag2idx.npy` | 标签映射 / label mapping |
| `data/ent_aug/*.txt` | 实体词典 / entity dictionaries |

按设备安装 PyTorch，再执行： / Install PyTorch for your device, then:

```bash
python -m pip install -r requirements-ner.txt
```

设置 `NER_MODE=auto` 并运行 `python run.py --model`。问答处理详情显示实际使用的实体识别路径。

Set `NER_MODE=auto` and run `python run.py --model`. Answer processing details show the extraction backend used.

标签映射使用历史 pickle 格式，请使用可信文件。 / The legacy label mapping uses pickle; use trusted files.
