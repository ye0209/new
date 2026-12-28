import os
import re

from dotenv import load_dotenv
from zai import ZhipuAiClient


load_dotenv()


class MissingApiKeyError(RuntimeError):
    """Raised when the required Zhipu API key is unavailable."""


class InvalidOutlineFormatError(RuntimeError):
    """Raised when the model omits the required outline sections."""


def _extract_outline_sections(raw_content: str) -> str:
    synopsis_heading = re.search(
        r"(?im)^[ \t#>*]*(?:[0-9一二三四五六七八九十]+[、.．)）]\s*)?故事梗概[^\n]*$",
        raw_content,
    )
    chapters_heading = re.search(
        r"(?im)^[ \t#>*]*(?:[0-9一二三四五六七八九十]+[、.．)）]\s*)?分章大纲[^\n]*$",
        raw_content,
    )
    if (
        synopsis_heading is None
        or chapters_heading is None
        or synopsis_heading.start() >= chapters_heading.start()
    ):
        raise InvalidOutlineFormatError(
            "模型没有按要求返回故事梗概和分章大纲，请重新生成。"
        )

    assumptions_heading = re.search(
        r"(?im)^[ \t#>*]*(?:[0-9一二三四五六七八九十]+[、.．)）]\s*)?"
        r"(?:需要作者确认|作者需要确认|需要确认|设定假设)[^\n]*$",
        raw_content[chapters_heading.end():],
    )
    chapters_end = (
        chapters_heading.end() + assumptions_heading.start()
        if assumptions_heading is not None
        else len(raw_content)
    )
    synopsis = raw_content[synopsis_heading.end():chapters_heading.start()].strip()
    chapters = raw_content[chapters_heading.end():chapters_end].strip()
    chapters = re.sub(r"(?:\n\s*---\s*)+$", "", chapters).strip()
    if not synopsis or not chapters:
        raise InvalidOutlineFormatError(
            "模型返回的大纲内容不完整，请重新生成。"
        )
    return f"## 故事梗概\n{synopsis}\n\n## 分章大纲\n{chapters}"


def is_api_key_configured() -> bool:
    return bool(os.getenv("ZHIPU_API_KEY", "").strip())


def generate_outline(
    *,
    title: str,
    genre: str,
    style: str,
    inspiration: str,
) -> str:
    api_key = os.getenv("ZHIPU_API_KEY", "").strip()
    if not api_key:
        raise MissingApiKeyError(
            "未找到 ZHIPU_API_KEY。请在项目根目录的 .env 文件中配置智谱 API Key。"
        )

    client = ZhipuAiClient(api_key=api_key)
    messages = [
        {
            "role": "system",
            "content": (
                "你是一名中文小说策划编辑。根据作者给定的设定协助构思，"
                "不要擅自推翻用户设定；输出清晰、可编辑的故事梗概和分章大纲。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"暂定书名：{title}\n"
                f"题材：{genre}\n"
                f"叙事风格：{style}\n"
                f"灵感与核心设想：\n{inspiration}\n\n"
                "只输出以下两个部分，并使用指定标题，不要添加开场白、结语、作者确认问题或设定假设：\n"
                "## 故事梗概\n一段约 150 字的故事梗概。\n"
                "## 分章大纲\n6 章分章大纲，每章包含标题、核心事件、结尾悬念，每章控制在约 100 字。"
                "不要直接写完整章节。"
            ),
        },
    ]
    response = client.chat.completions.create(
        model="glm-4.7-flash",
        messages=messages,
        temperature=0.8,
        max_tokens=4096,
    )

    choice = response.choices[0]
    content = choice.message.content
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("模型返回了空内容，请稍后重试。")

    content = content.strip()
    if getattr(choice, "finish_reason", None) == "length":
        continuation = client.chat.completions.create(
            model="glm-4.7-flash",
            messages=[
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        "上一条大纲因输出长度限制中断。请紧接最后一个完整字符继续，"
                        "不要重复已有内容，并补齐剩余章节和待确认设定。"
                    ),
                },
            ],
            temperature=0.6,
            max_tokens=2048,
        )
        continuation_choice = continuation.choices[0]
        continuation_content = continuation_choice.message.content
        if isinstance(continuation_content, str) and continuation_content.strip():
            content = f"{content}\n{continuation_content.strip()}"
        if getattr(continuation_choice, "finish_reason", None) == "length":
            content += "\n\n【提示：续写仍达到输出上限，请缩短大纲内容后重新生成。】"

    return _extract_outline_sections(content)


def generate_chapter(
    *,
    title: str,
    genre: str,
    style: str,
    outline: str,
    chapter_number: int,
    chapter_title: str,
    additional_instruction: str = "",
) -> str:
    api_key = os.getenv("ZHIPU_API_KEY", "").strip()
    if not api_key:
        raise MissingApiKeyError(
            "未找到 ZHIPU_API_KEY。请在项目根目录的 .env 文件中配置智谱 API Key。"
        )

    client = ZhipuAiClient(api_key=api_key)
    response = client.chat.completions.create(
        model="glm-4.7-flash",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是中文小说写作助手。严格遵守人物、世界观和章节大纲，"
                    "只输出本章正文，不复述任务说明或整份大纲。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"书名：{title}\n题材：{genre}\n目标风格：{style}\n"
                    f"全书大纲：\n{outline}\n\n"
                    f"请写第 {chapter_number} 章《{chapter_title}》。\n"
                    f"用户补充要求：{additional_instruction.strip() or '无'}\n"
                    "写成可编辑的章节初稿，推进本章核心事件，并在结尾留下自然的后续悬念。"
                ),
            },
        ],
        temperature=0.85,
        max_tokens=3000,
    )

    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("模型返回了空章节，请稍后重试。")
    return content.strip()
