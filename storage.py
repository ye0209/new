import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator


DATABASE_PATH = Path(
    os.getenv(
        "NOVEL_STUDIO_DB_PATH",
        str(Path(__file__).parent / "data" / "novel_studio.db"),
    )
)


@contextmanager
def _connection(
    db_path: str | Path = DATABASE_PATH,
) -> Generator[sqlite3.Connection, None, None]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db(db_path: str | Path = DATABASE_PATH) -> None:
    with _connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                genre TEXT NOT NULL,
                style TEXT NOT NULL,
                inspiration TEXT NOT NULL,
                outline TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chapters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                chapter_number INTEGER NOT NULL CHECK (chapter_number > 0),
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (project_id, chapter_number)
            );
            """
        )


def save_project(
    project: dict[str, str],
    outline: str = "",
    project_id: int | None = None,
    db_path: str | Path = DATABASE_PATH,
) -> int:
    title = project.get("title", "").strip()
    if not title:
        raise ValueError("项目标题不能为空。")

    values = (
        title,
        project.get("genre", "其他"),
        project.get("style", "细腻克制"),
        project.get("inspiration", ""),
        outline,
    )
    timestamp = _timestamp()
    with _connection(db_path) as connection:
        if project_id is None:
            cursor = connection.execute(
                """
                INSERT INTO projects
                    (title, genre, style, inspiration, outline, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (*values, timestamp, timestamp),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("无法取得新项目编号。")
            return int(cursor.lastrowid)

        cursor = connection.execute(
            """
            UPDATE projects
            SET title = ?, genre = ?, style = ?, inspiration = ?, outline = ?, updated_at = ?
            WHERE id = ?
            """,
            (*values, timestamp, project_id),
        )
        if cursor.rowcount == 0:
            raise LookupError(f"找不到编号为 {project_id} 的项目。")
        return project_id


def get_project(
    project_id: int,
    db_path: str | Path = DATABASE_PATH,
) -> dict[str, object] | None:
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM projects WHERE id = ?",
            (project_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_projects(db_path: str | Path = DATABASE_PATH) -> list[dict[str, object]]:
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM projects ORDER BY updated_at DESC, id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def save_chapter(
    project_id: int,
    chapter_number: int,
    title: str,
    content: str,
    db_path: str | Path = DATABASE_PATH,
) -> None:
    clean_title = title.strip()
    if chapter_number < 1:
        raise ValueError("章节序号必须大于 0。")
    if not clean_title:
        raise ValueError("章节标题不能为空。")

    timestamp = _timestamp()
    with _connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO chapters
                (project_id, chapter_number, title, content, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(project_id, chapter_number) DO UPDATE SET
                title = excluded.title,
                content = excluded.content,
                updated_at = excluded.updated_at
            """,
            (project_id, chapter_number, clean_title, content, timestamp, timestamp),
        )
        connection.execute(
            "UPDATE projects SET updated_at = ? WHERE id = ?",
            (timestamp, project_id),
        )


def list_chapters(
    project_id: int,
    db_path: str | Path = DATABASE_PATH,
) -> list[dict[str, object]]:
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT * FROM chapters
            WHERE project_id = ?
            ORDER BY chapter_number
            """,
            (project_id,),
        ).fetchall()
    return [dict(row) for row in rows]
