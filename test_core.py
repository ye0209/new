import csv
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import api_client
from genre_classifier import available_genres, evaluate_classifier, load_samples, predict_genre
from storage import get_project, init_db, list_chapters, list_projects, save_chapter, save_project
from style_classifier import evaluate_style_classifier, score_style, style_recommendations


class ApiClientTests(unittest.TestCase):
    def test_generate_outline_uses_glm_flash_without_network(self) -> None:
        class FakeCompletions:
            request: dict[str, object] = {}

            def create(self, **request: object) -> SimpleNamespace:
                self.request = request
                message = SimpleNamespace(
                    content=(
                        "你好，我按设定整理了内容。\n\n"
                        "### 1. 故事梗概\n一段故事梗概。\n\n"
                        "### 2. 分章大纲\n第一章：主角收到来信。\n\n"
                        "### 3. 需要作者确认的设定假设\n请确认结局。\n\n期待您的回复。"
                    )
                )
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        fake_completions = FakeCompletions()
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=fake_completions)
        )
        with patch.dict(os.environ, {"ZHIPU_API_KEY": "unit-test-key"}):
            with patch.object(api_client, "ZhipuAiClient", return_value=fake_client):
                outline = api_client.generate_outline(
                    title="测试故事",
                    genre="悬疑",
                    style="细腻克制",
                    inspiration="一封迟到的信。",
                )

        self.assertEqual(
            outline,
            "## 故事梗概\n一段故事梗概。\n\n## 分章大纲\n第一章：主角收到来信。",
        )
        self.assertEqual(fake_completions.request["model"], "glm-4.7-flash")
        user_message = fake_completions.request["messages"][1]
        self.assertIn("一封迟到的信", user_message["content"])

    def test_missing_api_key_is_reported(self) -> None:
        with patch.dict(os.environ, {"ZHIPU_API_KEY": ""}):
            with self.assertRaises(api_client.MissingApiKeyError):
                api_client.generate_outline(
                    title="测试故事",
                    genre="悬疑",
                    style="细腻克制",
                    inspiration="一封迟到的信。",
                )

    def test_generate_outline_continues_after_length_finish_reason(self) -> None:
        class FakeCompletions:
            requests: list[dict[str, object]] = []
            responses = [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="### 故事梗概\n部分梗概。"),
                            finish_reason="length",
                        )
                    ]
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=(
                                    "### 分章大纲\n第一章至第六章。\n\n"
                                    "### 需要作者确认的设定假设\n请确认。"
                                )
                            ),
                            finish_reason="stop",
                        )
                    ]
                ),
            ]

            def create(self, **request: object) -> SimpleNamespace:
                self.requests.append(request)
                return self.responses[len(self.requests) - 1]

        fake_completions = FakeCompletions()
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=fake_completions)
        )
        with patch.dict(os.environ, {"ZHIPU_API_KEY": "unit-test-key"}):
            with patch.object(api_client, "ZhipuAiClient", return_value=fake_client):
                outline = api_client.generate_outline(
                    title="测试故事",
                    genre="悬疑",
                    style="细腻克制",
                    inspiration="一封迟到的信。",
                )

        self.assertEqual(
            outline,
            "## 故事梗概\n部分梗概。\n\n## 分章大纲\n第一章至第六章。",
        )
        self.assertEqual(len(fake_completions.requests), 2)
        self.assertEqual(fake_completions.requests[0]["max_tokens"], 4096)
        self.assertIn("继续", fake_completions.requests[1]["messages"][-1]["content"])

    def test_generate_chapter_uses_outline_and_user_instruction(self) -> None:
        class FakeCompletions:
            request: dict[str, object] = {}

            def create(self, **request: object) -> SimpleNamespace:
                self.request = request
                message = SimpleNamespace(content="  章节初稿  ")
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        fake_completions = FakeCompletions()
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=fake_completions)
        )
        with patch.dict(os.environ, {"ZHIPU_API_KEY": "unit-test-key"}):
            with patch.object(api_client, "ZhipuAiClient", return_value=fake_client):
                chapter = api_client.generate_chapter(
                    title="测试故事",
                    genre="悬疑",
                    style="紧张冷峻",
                    outline="第一章：主角收到一封迟到的信。",
                    chapter_number=1,
                    chapter_title="迟到的信",
                    additional_instruction="控制在两段。",
                )

        self.assertEqual(chapter, "章节初稿")
        self.assertEqual(fake_completions.request["model"], "glm-4.7-flash")
        user_message = fake_completions.request["messages"][1]["content"]
        self.assertIn("第一章：主角收到一封迟到的信", user_message)
        self.assertIn("控制在两段", user_message)


class GenreClassifierTests(unittest.TestCase):
    def test_holdout_metrics_and_representative_prediction(self) -> None:
        metrics = evaluate_classifier()
        self.assertEqual(metrics["sample_count"], 132)
        self.assertEqual(metrics["test_count"], 33)
        self.assertGreaterEqual(metrics["accuracy"], 0.6)
        self.assertGreaterEqual(metrics["macro_f1"], 0.6)
        self.assertIn("悬疑", available_genres())
        self.assertEqual(
            predict_genre("侦探检查案发现场的指纹和线索。"),
            "悬疑",
        )

    def test_literary_holdout_is_not_part_of_training_samples(self) -> None:
        training_texts, _ = load_samples()
        with Path("data/genre_samples_public_domain.csv").open(
            encoding="utf-8",
            newline="",
        ) as csv_file:
            literary_samples = list(csv.DictReader(csv_file))

        with Path("data/wikidata_books_cc0.csv").open(
            encoding="utf-8",
            newline="",
        ) as csv_file:
            metadata = list(csv.DictReader(csv_file))

        literary_texts = {sample["text"] for sample in literary_samples}
        metadata_qids = {item["wikidata_qid"] for item in metadata}
        self.assertEqual(len(literary_samples), 5)
        self.assertTrue(set(training_texts).isdisjoint(literary_texts))
        self.assertTrue(
            all(sample["summary_origin"] == "original_project_summary" for sample in literary_samples)
        )
        self.assertTrue(
            {sample["wikidata_qid"] for sample in literary_samples}.issubset(metadata_qids)
        )


class StyleClassifierTests(unittest.TestCase):
    def test_holdout_metrics_and_style_scores(self) -> None:
        metrics = evaluate_style_classifier()
        self.assertEqual(metrics["sample_count"], 90)
        self.assertEqual(metrics["test_count"], 23)
        self.assertGreaterEqual(metrics["accuracy"], 0.7)
        self.assertGreaterEqual(metrics["macro_f1"], 0.7)

        scores = score_style(
            "雨水沿着窗玻璃慢慢滑落，像谁没说出口的话。她把手贴在杯壁上，热意一点点散去。"
        )
        self.assertEqual(max(scores, key=scores.get), "细腻克制")
        recommendations = style_recommendations("紧张冷峻", scores)
        self.assertEqual(len(recommendations), 2)
        self.assertIn("压缩长句", recommendations[0])
        self.assertIn("细腻克制", recommendations[1])


class StorageTests(unittest.TestCase):
    def test_project_and_chapter_create_update_read(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "test.db"
            init_db(database)
            project = {
                "title": "测试项目",
                "genre": "悬疑",
                "style": "细腻克制",
                "inspiration": "一封迟到的信。",
            }
            project_id = save_project(project, "初版大纲", db_path=database)
            save_project(
                {**project, "title": "更新后的项目"},
                "修订大纲",
                project_id,
                database,
            )
            save_chapter(project_id, 1, "第一章", "初稿", database)
            save_chapter(project_id, 1, "第一章修订", "修订稿", database)

            stored_project = get_project(project_id, database)
            chapters = list_chapters(project_id, database)
            self.assertEqual(len(list_projects(database)), 1)
            self.assertEqual(stored_project["title"], "更新后的项目")
            self.assertEqual(stored_project["outline"], "修订大纲")
            self.assertEqual(len(chapters), 1)
            self.assertEqual(chapters[0]["content"], "修订稿")


if __name__ == "__main__":
    unittest.main()
