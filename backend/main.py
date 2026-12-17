from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.database import create_job, get_job, init_db, list_jobs, update_job

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = PROJECT_ROOT / "storage" / "cases"

# Дефолтная VLM-модель (синхронизировано с harness.py / backend.agent_pipeline.py)
DEFAULT_MODEL = os.environ.get("CAD_VLM_MODEL", "opencode/nemotron-3.5-super-vl-free")
job_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()


async def worker_loop(worker_id: int) -> None:
    """Асинхронный фоновый воркер обработки задач из очереди."""
    while True:
        task = await job_queue.get()
        job_id = task["job_id"]
        try:
            await update_job(job_id, "processing_3d", 20, f"[Воркер {worker_id}] Анализ 3D STEP-модели...")
            # На Этапе 2-4 сюда подключится полный пайплайн (cad_engine + vision_slicer + agent_pipeline)
            from backend.agent_pipeline import run_full_pipeline

            report = await run_full_pipeline(
                job_id=job_id,
                case_name=task["case_name"],
                drawing_path=Path(task["drawing_path"]),
                step_path=Path(task["step_path"]),
                work_dir=Path(task["work_dir"]),
                model=task["model"],
                progress_cb=lambda st, pct, msg: update_job(job_id, st, pct, msg),
            )
            await update_job(job_id, "completed", 100, "Проверка завершена", report=report)
        except Exception as exc:
            await update_job(job_id, "failed", 100, "Ошибка выполнения", error=str(exc))
        finally:
            job_queue.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    workers = [asyncio.create_task(worker_loop(i)) for i in range(1, 4)]  # 3 параллельных воркера
    yield
    for w in workers:
        w.cancel()


app = FastAPI(title="CAD Inspection Server", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/storage", StaticFiles(directory=str(PROJECT_ROOT / "storage")), name="storage")


@app.post("/api/v1/jobs")
async def submit_job(
    drawing: UploadFile = File(...),
    step_file: UploadFile = File(...),
    case_name: str = Form("unnamed_part"),
    model: str = Form(DEFAULT_MODEL),
):
    job_id = uuid.uuid4().hex[:12]
    work_dir = STORAGE_DIR / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    drawing_path = work_dir / "drawing.png"
    step_path = work_dir / "candidate.step"
    drawing_path.write_bytes(await drawing.read())
    step_path.write_bytes(await step_file.read())

    await create_job(job_id, case_name)
    await job_queue.put(
        {
            "job_id": job_id,
            "case_name": case_name,
            "drawing_path": str(drawing_path),
            "step_path": str(step_path),
            "work_dir": str(work_dir),
            "model": model,
        }
    )
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/v1/jobs/{job_id}")
async def fetch_job(job_id: str):
    job = await get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    return job


@app.get("/api/v1/jobs")
async def fetch_all_jobs():
    return await list_jobs()


@app.get("/")
async def serve_frontend():
    index = PROJECT_ROOT / "frontend" / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"message": "CAD Inspection API is running. Open /docs for Swagger UI."}
