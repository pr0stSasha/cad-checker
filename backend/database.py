from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

DB_PATH = Path(__file__).resolve().parent.parent / "storage" / "jobs.db"


async def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                case_name TEXT NOT NULL,
                status TEXT NOT NULL,
                progress_percent INTEGER NOT NULL,
                stage_message TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error TEXT,
                report_json TEXT
            )
            """
        )
        await db.commit()


async def create_job(job_id: str, case_name: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO jobs (job_id, case_name, status, progress_percent, stage_message, created_at, updated_at)
            VALUES (?, ?, 'queued', 0, 'В очереди на обработку', ?, ?)
            """,
            (job_id, case_name, now, now),
        )
        await db.commit()


async def update_job(
    job_id: str,
    status: str,
    progress_percent: int,
    stage_message: str,
    error: str | None = None,
    report: dict[str, Any] | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    report_str = json.dumps(report, ensure_ascii=False) if report is not None else None
    async with aiosqlite.connect(DB_PATH) as db:
        if report_str is not None:
            await db.execute(
                """
                UPDATE jobs
                SET status = ?, progress_percent = ?, stage_message = ?, updated_at = ?, error = ?, report_json = ?
                WHERE job_id = ?
                """,
                (status, progress_percent, stage_message, now, error, report_str, job_id),
            )
        else:
            await db.execute(
                """
                UPDATE jobs
                SET status = ?, progress_percent = ?, stage_message = ?, updated_at = ?, error = ?
                WHERE job_id = ?
                """,
                (status, progress_percent, stage_message, now, error, job_id),
            )
        await db.commit()


async def get_job(job_id: str) -> dict[str, Any] | None:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)) as cur:
            row = await cur.fetchone()
            if not row:
                return None
            data = dict(row)
            data["report"] = json.loads(data.pop("report_json")) if data.get("report_json") else None
            return data


async def list_jobs(limit: int = 100) -> list[dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT job_id, case_name, status, progress_percent, stage_message, created_at, updated_at, error FROM jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]
