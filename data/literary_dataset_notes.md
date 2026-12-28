# 中文作品样本来源与许可

## Wikidata 元数据

`wikidata_books_cc0.csv` 中的 QID、书名和条目描述来自对应 Wikidata 实体。Wikidata 主命名空间的结构化数据采用 CC0-1.0。未从源条目确认的中文描述留空，不自行翻译后伪装成 Wikidata 原文。

## 原创梗概与题材标签

`genre_samples_public_domain.csv` 的梗概由本项目原创改写，不复制 Wikidata、Gutenberg 或 Wikipedia 的情节简介。题材标签由项目手工指定，仅代表本项目的单一主标签；经典作品还可能同时属于其他文学类型。

对应 Project Gutenberg 页面：

- 红楼梦：<https://www.gutenberg.org/ebooks/24264>
- 西游记：<https://www.gutenberg.org/ebooks/23962>
- 三国志演义：<https://www.gutenberg.org/ebooks/23950>
- 水浒传：<https://www.gutenberg.org/ebooks/23863>
- 封神演义：<https://www.gutenberg.org/ebooks/23910>

上述页面标注作品在美国属于公有领域。Project Gutenberg 同时提醒，其他国家/地区的使用者需要自行核对当地法律；其数字版本也可能包含独立的整理/校订因素。本项目只将其作为核对作品身份与故事背景的来源，不复制原文或 Gutenberg 页面简介。

## 使用范围

这 5 条是小规模外部样本，用于观察中文题材模型在经典作品简介上的表现；它们不并入 `genre_samples.csv` 训练集。当前独立评估准确率为 40%、Macro-F1 为 0.20。样本量和类别分布不足以代表真实语料的统计效果。使用前仍应确认课程提交和再分发要求。
