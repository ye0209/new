import streamlit as st

from api_client import (
    InvalidOutlineFormatError,
    MissingApiKeyError,
    generate_chapter,
    generate_outline,
    is_api_key_configured,
)
from genre_classifier import evaluate_classifier, predict_genre
from storage import get_project, init_db, list_chapters, list_projects, save_chapter, save_project
from style_classifier import evaluate_style_classifier, score_style, style_recommendations


st.set_page_config(
    page_title="叙事工坊 | 小说辅助创作",
    page_icon="✍",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
st.session_state.setdefault("active_project_id", None)
st.session_state.setdefault("title_input", "")
st.session_state.setdefault("genre_input", "")
st.session_state.setdefault("style_choice", "细腻克制")
st.session_state.setdefault("inspiration_input", "")
st.session_state.setdefault("chapter_number_input", 1)
st.session_state.setdefault("chapter_title_input", "")
st.session_state.setdefault("chapter_content_input", "")
st.session_state.setdefault("chapter_prompt_input", "")


def clear_chapter_fields_on_number_change() -> None:
    st.session_state["chapter_title_input"] = ""
    st.session_state["chapter_prompt_input"] = ""
    st.session_state["chapter_content_input"] = ""


st.markdown(
    """
    <style>
    :root {
        --ink: #1d2925;
        --muted: #69756f;
        --paper: #f5f6f2;
        --panel: #ffffff;
        --pine: #173d32;
        --coral: #c94f3d;
        --line: #dfe5df;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stSidebar"] { background: var(--pine); }
    [data-testid="stSidebar"] * { color: #f5f6f2; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #d5e0d9; }
    h1, h2, h3 { color: var(--ink); }
    h1 { font-family: Georgia, "Noto Serif SC", serif; letter-spacing: 0; }
    .eyebrow {
        color: var(--coral);
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .subtle { color: var(--muted); }
    div.stButton > button[kind="primaryFormSubmit"] {
        background: var(--coral);
        border: 0;
        color: #fff;
        font-weight: 700;
        min-height: 2.8rem;
    }
    div.stButton > button[kind="primaryFormSubmit"]:hover {
        background: #aa3f30;
        color: #fff;
    }
    [data-testid="stForm"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

projects = list_projects()
project_titles = {int(project["id"]): str(project["title"]) for project in projects}

with st.sidebar:
    st.markdown("### 叙事工坊")
    st.caption("NOVEL STUDIO · 创作工作台")
    st.divider()
    st.markdown("**当前项目**")
    active_project_id = st.session_state["active_project_id"]
    st.write(project_titles.get(active_project_id, "尚未创建"))
    if projects:
        selected_project_id = st.selectbox(
            "已保存作品",
            options=list(project_titles),
            format_func=lambda project_id: project_titles[project_id],
            key="project_selector",
        )
        if st.button("载入所选作品", use_container_width=True):
            project = get_project(selected_project_id)
            if project is not None:
                st.session_state["active_project_id"] = int(project["id"])
                st.session_state["title_input"] = str(project["title"])
                st.session_state["genre_input"] = str(project["genre"])
                st.session_state["style_choice"] = str(project["style"])
                st.session_state["inspiration_input"] = str(project["inspiration"])
                st.session_state["outline"] = str(project["outline"])
                st.session_state["outline_editor"] = str(project["outline"])
                st.session_state["draft_settings"] = {
                    "title": str(project["title"]),
                    "genre": str(project["genre"]),
                    "style": str(project["style"]),
                    "inspiration": str(project["inspiration"]),
                }
                st.session_state.pop("genre_prediction", None)
                st.session_state["storage_notice"] = "作品已载入。"
                st.rerun()
    else:
        st.caption("还没有保存的作品")

    if st.button("新建空白作品", use_container_width=True):
        st.session_state["active_project_id"] = None
        st.session_state["title_input"] = ""
        st.session_state["genre_input"] = ""
        st.session_state["style_choice"] = "细腻克制"
        st.session_state["inspiration_input"] = ""
        st.session_state["outline_editor"] = ""
        st.session_state["chapter_number_input"] = 1
        st.session_state["chapter_title_input"] = ""
        st.session_state["chapter_content_input"] = ""
        st.session_state.pop("draft_settings", None)
        st.session_state.pop("outline", None)
        st.session_state.pop("genre_prediction", None)
        st.session_state["storage_notice"] = "已新建空白作品。"
        st.rerun()
    st.divider()
    st.markdown("**创作流程**")
    st.markdown("1. 故事设定")
    st.markdown("2. 生成大纲")
    st.markdown("3. 编写章节")
    st.markdown("4. 检查设定")
    st.divider()
    st.caption("大模型：智谱 GLM-4.7-Flash")
    key_status = "已配置" if is_api_key_configured() else "未配置"
    st.caption(f"API Key：{key_status}")
    st.caption("小模型：中文题材分类")
    with st.expander("分类器测试指标"):
        metrics = evaluate_classifier()
        st.caption(f"原创演示样本：{metrics['sample_count']} 条；测试集：{metrics['test_count']} 条")
        st.metric("测试准确率", f"{metrics['accuracy']:.1%}")
        st.metric("Macro-F1", f"{metrics['macro_f1']:.3f}")
    with st.expander("风格小模型测试指标"):
        style_metrics = evaluate_style_classifier()
        st.caption(f"原创风格样本：{style_metrics['sample_count']} 条；测试集：{style_metrics['test_count']} 条")
        st.metric("测试准确率", f"{style_metrics['accuracy']:.1%}")
        st.metric("Macro-F1", f"{style_metrics['macro_f1']:.3f}")

st.markdown('<div class="eyebrow">AI-assisted fiction workspace</div>', unsafe_allow_html=True)
st.title("把一个念头，慢慢写成故事。")
st.markdown(
    '<p class="subtle">先定下故事的方向。大纲由模型辅助生成，最终取舍始终由作者决定。</p>',
    unsafe_allow_html=True,
)
storage_notice = st.session_state.pop("storage_notice", None)
if storage_notice:
    st.success(storage_notice)

settings_col, preview_col = st.columns([1.15, 0.85], gap="large")

with settings_col:
    st.subheader("故事设定")
    with st.form("story_settings"):
        title = st.text_input("暂定书名", placeholder="例如：雾港来信", key="title_input")
        genre_col, style_col = st.columns(2)
        with genre_col:
            genre_input = st.text_input(
                "题材",
                placeholder="例如：悬疑、奇幻、科幻、言情",
                key="genre_input",
            )
        with style_col:
            style = st.selectbox(
                "叙事风格",
                ["细腻克制", "轻快幽默", "紧张冷峻", "浪漫抒情", "自定义"],
                key="style_choice",
            )
        inspiration = st.text_area(
            "灵感与核心设想",
            placeholder="写下一句话、一个人物、一处场景，或你想探索的问题……",
            height=170,
            key="inspiration_input",
        )
        generate_col, save_col = st.columns(2)
        with generate_col:
            submitted = st.form_submit_button(
                "生成故事大纲",
                type="primary",
                use_container_width=True,
            )
        with save_col:
            save_clicked = st.form_submit_button("保存作品", use_container_width=True)

    if submitted or save_clicked:
        if not genre_input.strip():
            st.error("请先输入故事题材。")
        elif not inspiration.strip():
            st.error("先写下一段灵感或故事设想，再保存或生成大纲。")
        else:
            predicted_genre = predict_genre(inspiration)
            genre = genre_input.strip()
            st.session_state["genre_prediction"] = predicted_genre
            draft = {
                "title": title.strip() or "未命名故事",
                "genre": genre,
                "style": style,
                "inspiration": inspiration.strip(),
            }
            st.session_state["draft_settings"] = draft
            if save_clicked:
                outline = st.session_state.get(
                    "outline_editor",
                    st.session_state.get("outline", ""),
                )
                try:
                    project_id = save_project(
                        draft,
                        outline,
                        st.session_state["active_project_id"],
                    )
                    st.session_state["active_project_id"] = project_id
                    st.session_state["storage_notice"] = "作品和大纲已保存。"
                    st.rerun()
                except (ValueError, LookupError) as error:
                    st.error(str(error))
            else:
                st.session_state.pop("outline", None)
                st.session_state.pop("outline_editor", None)
                try:
                    with st.spinner("正在整理故事冲突与章节走向……"):
                        st.session_state["outline"] = generate_outline(**draft)
                        st.session_state["outline_editor"] = st.session_state["outline"]
                    st.success("大纲已生成，可以继续编辑。")
                except MissingApiKeyError as error:
                    st.error(str(error))
                except InvalidOutlineFormatError as error:
                    st.error(f"{error} 可以再点击一次“生成故事大纲”。")
                except Exception:
                    st.error(
                        "模型可能暂时繁忙或请求受限，请稍后重试；"
                        "若持续失败，请检查 API Key 和智谱控制台额度。"
                    )

with preview_col:
    st.subheader("创作结果")
    if "draft_settings" in st.session_state:
        draft = st.session_state["draft_settings"]
        st.markdown(f"**{draft['title']}** · {draft['genre']} · {draft['style']}")
        if "genre_prediction" in st.session_state:
            st.info(
                f"当前题材建议使用{st.session_state['genre_prediction']}，"
                "可重新选择题材再次生成。"
            )
            st.caption(f"本次生成采用题材：{draft['genre']}")
        if "outline" in st.session_state:
            st.text_area(
                "可编辑的大纲草稿",
                height=460,
                key="outline_editor",
            )
        else:
            st.write(draft["inspiration"])
            st.info("填写灵感并提交后，大纲会显示在这里。")
    else:
        st.markdown(
            """
            <div style="background:#fff;border:1px dashed #bdc9c0;border-radius:8px;padding:2rem;">
                <div style="color:#c94f3d;font-size:0.78rem;font-weight:700;">从这里开始</div>
                <h3 style="font-family:Georgia,'Noto Serif SC',serif;margin:0.6rem 0;">故事还在等待第一笔</h3>
                <p style="color:#69756f;margin-bottom:0;">填写左侧设定后，故事梗概与章节大纲会出现在这里。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
st.subheader("章节手稿")
active_project_id = st.session_state["active_project_id"]
if active_project_id is None:
    st.info("先保存作品，再添加章节手稿。")
else:
    chapters = list_chapters(active_project_id)
    project_settings = st.session_state.get("draft_settings") or get_project(active_project_id)
    project_settings = project_settings or {}

    if chapters:
        chapter_titles = {
            int(chapter["chapter_number"]): str(chapter["title"])
            for chapter in chapters
        }
        selected_chapter_number = st.selectbox(
            "已保存章节",
            options=list(chapter_titles),
            format_func=lambda number: f"第 {number} 章 · {chapter_titles[number]}",
            key="chapter_selector",
        )
        if st.button("载入章节内容"):
            selected_chapter = next(
                chapter
                for chapter in chapters
                if int(chapter["chapter_number"]) == selected_chapter_number
            )
            st.session_state["chapter_number_input"] = int(
                selected_chapter["chapter_number"]
            )
            st.session_state["chapter_title_input"] = str(selected_chapter["title"])
            st.session_state["chapter_content_input"] = str(selected_chapter["content"])
            st.rerun()

    chapter_number = st.number_input(
        "章节序号",
        min_value=1,
        step=1,
        key="chapter_number_input",
        on_change=clear_chapter_fields_on_number_change,
    )
    chapter_title = st.text_input("章节标题", key="chapter_title_input")
    st.text_area(
        "本章补充要求",
        placeholder="例如：减少解释性对白，增加环境细节，结尾留下一个未解问题。",
        height=90,
        key="chapter_prompt_input",
    )

    if st.button("生成章节草稿", type="primary", use_container_width=True):
        outline = st.session_state.get(
            "outline_editor",
            st.session_state.get("outline", str(project_settings.get("outline", ""))),
        )
        if not outline.strip():
            st.warning("先生成并保存故事大纲，再生成章节。")
        elif not project_settings:
            st.warning("找不到当前作品设定，请重新载入作品。")
        else:
            try:
                with st.spinner("正在根据大纲撰写章节草稿……"):
                    st.session_state["chapter_content_input"] = generate_chapter(
                        title=str(project_settings.get("title", "未命名故事")),
                        genre=str(project_settings.get("genre", "其他")),
                        style=str(project_settings.get("style", "细腻克制")),
                        outline=outline,
                        chapter_number=int(chapter_number),
                        chapter_title=chapter_title.strip() or f"第 {int(chapter_number)} 章",
                        additional_instruction=st.session_state["chapter_prompt_input"],
                    )
                st.success("章节草稿已生成，请检查风格评分并自行修改。")
            except MissingApiKeyError as error:
                st.error(str(error))
            except Exception:
                st.error("章节生成失败。请稍后重试，或检查 API Key 和智谱控制台额度。")

    if "pending_chapter_rewrite" in st.session_state:
        st.session_state["chapter_content_input"] = st.session_state.pop(
            "pending_chapter_rewrite"
        )

    chapter_content = st.text_area(
        "章节正文",
        height=360,
        key="chapter_content_input",
    )

    if chapter_content.strip():
        scores = score_style(chapter_content)
        requested_style = str(project_settings.get("style", "自定义"))
        score_style_name = {
            "浪漫抒情": "细腻克制",
            "自定义": max(scores, key=scores.get),
        }.get(requested_style, requested_style)
        target_score = scores.get(score_style_name, 0.0)
        predicted_style = max(scores, key=scores.get)
        st.metric("目标风格匹配度", f"{target_score:.0%}")
        recommendations = style_recommendations(score_style_name, scores)
        st.markdown("**建议补充要求**")
        for recommendation in recommendations:
            st.markdown(f"- {recommendation}")
        st.caption("建议由风格分类结果映射生成，仅作写作参考，不是逐句语义诊断。")
        if st.button("按目标风格重写本章"):
            outline = st.session_state.get(
                "outline_editor",
                st.session_state.get("outline", str(project_settings.get("outline", ""))),
            )
            try:
                with st.spinner("正在按目标风格调整章节……"):
                    rewritten_chapter = generate_chapter(
                        title=str(project_settings.get("title", "未命名故事")),
                        genre=str(project_settings.get("genre", "其他")),
                        style=requested_style,
                        outline=outline,
                        chapter_number=int(chapter_number),
                        chapter_title=chapter_title.strip() or f"第 {int(chapter_number)} 章",
                        additional_instruction=(
                            f"作者补充要求：{st.session_state['chapter_prompt_input'].strip() or '无'}\n"
                            f"分类器参考建议：{' '.join(recommendations)}\n"
                            f"请重写当前草稿，使其更符合“{requested_style}”。"
                            "优先遵守作者补充要求，分类器建议仅供参考。"
                        ),
                    )
                st.session_state["pending_chapter_rewrite"] = rewritten_chapter
                st.session_state["storage_notice"] = "本章已按目标风格重写，请检查并保存。"
                st.rerun()
            except MissingApiKeyError as error:
                st.error(str(error))
            except Exception:
                st.error("重写失败。请稍后重试，或检查 API Key 和智谱控制台额度。")

    save_chapter_clicked = st.button("保存章节", type="primary")

    if save_chapter_clicked:
        if not chapter_content.strip():
            st.error("章节正文不能为空。")
        else:
            try:
                save_chapter(
                    active_project_id,
                    int(chapter_number),
                    chapter_title,
                    chapter_content,
                )
                st.session_state["storage_notice"] = f"第 {int(chapter_number)} 章已保存。"
                st.rerun()
            except ValueError as error:
                st.error(str(error))

    for chapter in chapters:
        with st.expander(
            f"第 {chapter['chapter_number']} 章 · {chapter['title']}"
        ):
            st.write(chapter["content"])