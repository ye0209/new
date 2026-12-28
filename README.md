# 叙事工坊：小说辅助创作系统

一个使用 Python、Streamlit 和大语言模型辅助小说构思与写作的课程实习项目。

## 当前阶段

当前提供故事设定工作台、故事大纲和章节生成、中文题材建议、章节风格评分及 SQLite 持久化：作者手动输入题材后，大模型按该题材生成大纲；小模型根据灵感在结果区提出题材建议，作者可修改题材再重新生成。章节草稿生成后由小模型显示目标风格匹配度和建议补充要求，用户可随时选择按目标风格重写或自行编辑。作品、大纲和章节保存在本机数据库中。

大纲生成上限为 4096 tokens；若 API 明确返回长度截断，客户端会自动续写一次，并在续写仍被截断时提示用户缩短内容后重试。

## 运行

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

浏览器打开 Streamlit 输出的本地地址即可使用。

首次配置时，将 `.env.example` 复制为 `.env`，再在 `.env` 中填写 `ZHIPU_API_KEY`。不要将 `.env` 提交到版本库，也不要把密钥发到聊天中。

## 计划中的模块

- `api_client.py`：封装智谱 GLM-4.7-Flash API 调用和故事大纲生成。
- `genre_classifier.py`：训练并调用题材/情绪小模型。
- `storage.py`：保存小说项目、角色设定和章节内容。

SQLite 数据库默认路径为 `data/novel_studio.db`，文件已由 `.gitignore` 排除在版本控制之外。
如需更换数据库位置，可设置环境变量 `NOVEL_STUDIO_DB_PATH`。

API 密钥通过环境变量 `ZHIPU_API_KEY` 配置，不要把密钥提交到版本库。

## 小模型数据说明

`data/genre_samples.csv` 包含 132 条原创标注短句，覆盖悬疑、奇幻、科幻、言情、现实和历史六类。程序使用固定随机种子进行 25% 分层留出评估，当前留出集准确率 69.7%、Macro-F1 0.691。

`data/style_samples.csv` 包含 90 条原创短文本，覆盖细腻克制、紧张冷峻和轻快幽默三类。风格分类器使用字符级 TF-IDF + Logistic Regression；可用 25% 分层留出集评估。当前留出集准确率 87.0%、Macro-F1 0.871。样本为人工构造，规模较小，指标不代表真实小说语料泛化能力。

另外，`data/wikidata_books_cc0.csv` 记录 5 条 Wikidata 中文书目元数据，结构化字段依 Wikidata 的 CC0 许可；未确认是中文的描述留空。`data/genre_samples_public_domain.csv` 是 5 条本项目原创改写的公版作品简介和人工题材标签，作为独立外部抽测，不并入训练集。对应 Project Gutenberg 页面标注“Public domain in the USA”；其他地区使用前仍需自行确认当地版权规则。

运行 `python evaluate_literary_samples.py` 可复现外部抽测。当前模型在 5 条上的准确率为 60%、Macro-F1 为 0.367；样本极少且类别分布不平衡，只能用于发现域偏差，不能作为稳定性能结论。`data/raw/tnews_public.zip` 是新闻分类候选集，压缩包未声明明确再分发许可，因此不用于小说题材模型，也不纳入项目版本控制。

来源细节和字段边界见 `data/literary_dataset_notes.md`。