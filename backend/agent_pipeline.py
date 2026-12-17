from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Awaitable, Callable

from dotenv import load_dotenv

from backend.cad_engine import CadEngine
from backend.validator import validate_inputs
from backend.vision_slicer import slice_drawing

load_dotenv()

EXTRACT_2D_PROMPT = """Ты — строгий инженер-контролёр. Твоя первая задача — определить, является ли изображение МАШИНОСТРОИТЕЛЬНЫМ ЧЕРТЕЖОМ детали (с проекциями, выносными и размерными линиями, диаметрами Ø, допусками или рамкой).

Если на изображении рисунок, график, фотография - любое изображение, на котором нет конкретных данных о деталиы — НЕМЕДЛЕННО верни ТОЛЬКО этот JSON и больше ничего:
{
  "is_valid_engineering_drawing": false,
  "rejection_reason": "<что именно изображено на картинке вместо чертежа>"
}

Если это действительно машиностроительный чертёж, выпиши ВСЕ конструктивные элементы, размеры и допуски в формате:
{
  "is_valid_engineering_drawing": true,
  "general_tolerances": "<общие неуказанные допуски из штампа, если есть>",
  "dimensions": [
    {
      "id": "d1",
      "dim_type": "<diameter | radius | fillet | chamfer | linear | angle | tolerance>",
      "element_name": "<краткое название элемента>",
      "raw_text": "<точная надпись с чертежа>",
      "nominal_mm": <float или null>,
      "tolerance_plus": <float или null>,
      "tolerance_minus": <float или null>,
      "spatial_relation": "<взаимное расположение>",
      "view_name": "<вид или разрез>"
    }
  ]
}
"""

VERIFY_3D_PROMPT = """Ты — главный эксперт по нормоконтролю и сверке 2D-чертежей с 3D CAD-моделями.
НЕ запускай shell-команды — все данные уже посчитаны и приложены в файлах.

Тебе переданы:
1. `extracted_2d.json`: список всех элементов, размеров, допусков и взаимных привязок, вытащенных с чертежа.
2. `3d_compact.json`: точные измерения 3D STEP-модели (общие габариты, объединённые цилиндры/отверстия с координатами осей, вычисленные расстояния между параллельными плоскостями, найденные фаски и скругления, а также список граней `F1..Fn` с `bbox_mm`).
3. Главная HLR-проекция 3D-модели (`view_xy.png`).

Строгие правила инженерной сверки:
- Проверь КАЖДЫЙ пункт из `extracted_2d.json` по данным `3d_compact.json` и проекции `view_xy.png`.
- Проверяй не только номинал, но и геометрический класс и взаимное расположение (отношения размеров, симметрию, соосность по `axis_origin_mm` и `bbox_mm`).
- Если чертёж требует диаметр `Ø35` (`diameter`), а в 3D есть только расстояние `35.0 мм` между двумя плоскими стенками пазов (`computed_linear_dimensions`) — это `mismatch` (подмена цилиндра плоскими пазами).
- Проверяй наличие скруглений (`fillets`) и фасок (`chamfers`). Если на чертеже указаны `R0.5` или `1.6x45°`, а в `chamfers_and_fillets` они отсутствуют — ставь `mismatch` и оставляй `evidence_faces: []`.
- Если номинал совпадает (например `Ø12.000` для `Ø12 H7`), но посадка `H7` не проверяется по номинальной 3D-модели — ставь `partial`.
- Указывай конкретные ID граней (`evidence_faces`, например `["F23"]`) и точное отклонение `delta_mm = measured_3d_mm - nominal_2d_mm`.

Верни СТРОГО валидный JSON (без лишнего текста):
{
  "summary": {
    "total_elements": <int>,
    "matched_count": <int>,
    "partial_count": <int>,
    "mismatched_count": <int>,
    "match_rate_percent": <float>
  },
  "items": [
    {
      "id": "d1",
      "dim_type": "<diameter | radius | fillet | chamfer | linear | angle | tolerance>",
      "element_name": "<название элемента>",
      "drawing_requirement": "<требование с чертежа>",
      "nominal_2d_mm": <float или null>,
      "measured_3d_mm": <float или null>,
      "delta_mm": <float или null>,
      "status": "<nominal_match | nominal_difference | mismatch | partial | not_verifiable | context>",
      "evidence_faces": ["F23"],
      "comment_ru": "<чёткое инженерное обоснование: где -> требование -> что измерено в 3D (включая взаимное расположение) -> вывод>"
    }
  ]
}
"""

def _find_opencode_bin() -> str:
    for name in ("opencode-cli", "opencode"):
        found = shutil.which(name)
        if found:
            return found

    roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
        Path(os.environ.get("ProgramFiles", "C:\\Program Files")),
        Path(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)")),
    ]
    for root in roots:
        if not root.exists():
            continue
        for pattern in ("*OpenCode*/**/opencode-cli.exe", "*OpenCode*/**/opencode.exe", "*opencode*/**/opencode-cli.exe"):
            matches = list(root.glob(pattern))
            if matches:
                return str(matches[0])

    raise FileNotFoundError("Не найден исполняемый файл OpenCode CLI.")

def _extract_json_block(text: str) -> dict[str, Any]:
    raw = text.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Модель вернула некорректный ответ без JSON:\n{raw[:500]}")
    return json.loads(raw[start : end + 1])

def _call_opencode_sync(model: str, files: list[Path], prompt: str) -> dict[str, Any]:
    opencode_bin = _find_opencode_bin()
    oc_model = os.environ.get("OPENCODE_MODEL") or (
        model if "/" in model else "opencode/nemotron-3.5-super-vl-free"
    )
    oc_timeout = int(os.environ.get("OPENCODE_TIMEOUT", "600"))

    work_dir = files[0].parent if files else Path(".")
    prompt_file = work_dir / "_prompt_task.txt"
    prompt_file.write_text(prompt, encoding="utf-8")

    cmd = [opencode_bin, "run", "-m", oc_model]
    for f in files:
        cmd.extend(["-f", str(f.resolve())])
    cmd.extend([
        "-f",
        str(prompt_file.resolve()),
        "Follow instructions in _prompt_task.txt strictly and output ONLY valid JSON.",
    ])

    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=oc_timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Ошибка OpenCode CLI (код {proc.returncode}): {proc.stderr[:300]}")
    return _extract_json_block(proc.stdout or "")


async def run_full_pipeline(
    job_id: str,
    case_name: str,
    drawing_path: Path,
    step_path: Path,
    work_dir: Path,
    model: str = "opencode/nemotron-3.5-super-vl-free",
    api_key: str | None = None,
    progress_cb: Callable[[str, int, str], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    local_drawing = work_dir / "drawing.png"
    if drawing_path.resolve() != local_drawing.resolve():
        shutil.copy2(drawing_path, local_drawing)

    if progress_cb:
        await progress_cb("processing_3d", 10, "Валидация входного чертежа и 3D STEP-файла...")
    validation_info = await asyncio.to_thread(validate_inputs, local_drawing, step_path)

    if progress_cb:
        await progress_cb("processing_3d", 25, "Вычисление геометрии STEP и рендеринг 3D-проекций...")

    views_dir = work_dir / "views_3d"
    engine = await asyncio.to_thread(CadEngine, step_path)
    cad_report = await asyncio.to_thread(engine.build_full_3d_report, views_dir)
    (work_dir / "3d_report.json").write_text(
        json.dumps(cad_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if progress_cb:
        await progress_cb("processing_2d", 45, "Сегментация видов и нарезка зон чертежа...")

    crops_dir = work_dir / "crops_2d"
    crops = await asyncio.to_thread(slice_drawing, local_drawing, crops_dir)

    if progress_cb:
        await progress_cb("processing_2d", 65, f"Извлечение элементов и размеров с чертежа ({model})...")

    extract_files = [local_drawing] + [Path(c["path"]) for c in crops[:4]]
    extracted_2d = await asyncio.to_thread(_call_opencode_sync, model, extract_files, EXTRACT_2D_PROMPT)

    if extracted_2d.get("is_valid_engineering_drawing") is False:
        raise ValueError("VLM-контроль: загруженное изображение не является машиностроительным чертежом.")

    extracted_file = work_dir / "extracted_2d.json"
    extracted_file.write_text(json.dumps(extracted_2d, ensure_ascii=False, indent=2), encoding="utf-8")

    if progress_cb:
        await progress_cb("verifying", 82, "Сверка размеров и взаимных привязок с 3D-моделью...")

    compact_3d = {
        "overall_dimensions_mm": cad_report["overall_dimensions_mm"],
        "volume_mm3": cad_report["volume_mm3"],
        "grouped_cylinders": cad_report["grouped_cylinders"],
        "chamfers_and_fillets": cad_report["chamfers_and_fillets"],
        "computed_linear_dimensions": [
            d for d in cad_report["computed_linear_dimensions"] if d.get("relation") == "opposite_walls"
        ],
        "faces_summary": [
            {
                "id": f["id"],
                "type": f["type"],
                "diameter_mm": f.get("diameter_mm"),
                "radius_mm": f.get("radius_mm") or f.get("minor_radius_mm"),
                "bbox_mm": f["bbox_mm"],
                "is_internal": f["is_internal"],
            }
            for f in cad_report["all_faces"]
        ],
    }
    compact_3d_file = work_dir / "3d_compact.json"
    compact_3d_file.write_text(json.dumps(compact_3d, ensure_ascii=False, indent=2), encoding="utf-8")

    verify_files = [extracted_file, compact_3d_file]
    if "view_xy" in cad_report.get("rendered_views", {}):
        verify_files.append(Path(cad_report["rendered_views"]["view_xy"]))

    final_verification = await asyncio.to_thread(
        _call_opencode_sync, model, verify_files, VERIFY_3D_PROMPT
    )

    if progress_cb:
        await progress_cb("verifying", 94, "Отрисовка карты расхождений на 3D-модели...")

    items = final_verification.get("items", [])
    diff_overlay_path = work_dir / "diff_overlay.png"
    await asyncio.to_thread(engine.render_diff_overlay, items, diff_overlay_path)

    return {
        "job_id": job_id,
        "case_name": case_name,
        "model_used": model,
        "validation": validation_info,
        "summary": final_verification.get("summary", {}),
        "items": items,
        "artifacts": {
            "drawing": f"/storage/cases/{job_id}/drawing.png",
            "diff_overlay": f"/storage/cases/{job_id}/diff_overlay.png",
            "views_3d": {
                k: f"/storage/cases/{job_id}/views_3d/{Path(v).name}"
                for k, v in cad_report.get("rendered_views", {}).items()
            },
            "crops_2d": [f"/storage/cases/{job_id}/crops_2d/{Path(c['path']).name}" for c in crops],
        },
    }
