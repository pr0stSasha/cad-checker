from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from backend.agent_pipeline import _call_opencode_sync, run_full_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent

JUDGE_PROMPT = """Ты — эксперт-метролог и судья по оценке качества ИИ-агентов нормоконтроля.
Тебе даны два JSON-отчёта по одной и той же детали (прикреплены в файлах `gt_items.json` и `cand_items.json`).
НЕ запускай shell-команды — просто прочитай оба приложенных файла.

Сопоставь каждый элемент из `gt_items.json` с наиболее близким по смыслу элементом из `cand_items.json`.

Верни СТРОГО валидный JSON (без лишнего текста):
{
  "gt_total": <int, число элементов в gt_items.json>,
  "matched_elements": <int, сколько элементов из GT найдено у CANDIDATE>,
  "matched_measurements": <int, у скольких найденных элементов измерение 3D (measured_3d_mm) совпадает с GT с точностью до 0.05 мм или оба верно указали отсутствие>,
  "matched_statuses": <int, у скольких найденных элементов итоговый status совпадает с GT>,
  "pairs": [
    {
      "gt_id": "d1",
      "candidate_id": "d2 или null",
      "element_matched": true,
      "measurement_matched": true,
      "status_matched": true,
      "note": "<краткий комментарий>"
    }
  ]
}
"""

def _find_case_files(case_dir: Path) -> tuple[Path, Path] | None:
    sub = case_dir / "inputs" if (case_dir / "inputs").exists() else case_dir
    pngs = list(sub.glob("*.png")) + list(sub.glob("*.jpg"))
    steps = list(sub.glob("*.step")) + list(sub.glob("*.stp"))
    if not pngs or not steps:
        return None
    drawing = next((p for p in pngs if "drawing" in p.name.lower()), pngs[0])
    step = next((s for s in steps if "candidate" in s.name.lower()), steps[0])
    return drawing, step

async def judge_reports(
    gt_report: dict[str, Any],
    cand_report: dict[str, Any],
    tmp_dir: Path,
    judge_model: str = "opencode/nemotron-3.5-super-vl-free",
) -> dict[str, Any]:
    """Семантическое сравнение эталонного отчёта и отчёта агента через бесплатный OpenCode CLI."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    gt_f = tmp_dir / "gt_items.json"
    cand_f = tmp_dir / "cand_items.json"
    gt_f.write_text(json.dumps(gt_report.get("items", []), ensure_ascii=False, indent=2), encoding="utf-8")
    cand_f.write_text(json.dumps(cand_report.get("items", []), ensure_ascii=False, indent=2), encoding="utf-8")

    return await asyncio.to_thread(_call_opencode_sync, judge_model, [gt_f, cand_f], JUDGE_PROMPT)

async def run_benchmark(
    dataset_dir: str | Path,
    out_dir: str | Path = "eval_results",
    gt_model: str = "opencode/nemotron-3.5-super-vl-free",
    agent_model: str = "opencode/nemotron-3.5-super-vl-free",
    concurrency: int = 2,
    limit: int | None = None,
) -> dict[str, Any]:
    """Асинхронный прогон датасета с расчётом метрик относительно Ground Truth (0 руб.)."""
    dataset_path = Path(dataset_dir)
    output_path = Path(out_dir)
    gt_dir = output_path / "gt"
    cand_dir = output_path / "candidate"
    judge_dir = output_path / "judge"
    for d in (gt_dir, cand_dir, judge_dir):
        d.mkdir(parents=True, exist_ok=True)

    cases = sorted([p for p in dataset_path.iterdir() if p.is_dir()])
    if limit:
        cases = cases[:limit]

    sem = asyncio.Semaphore(concurrency)

    async def process_one(case_dir: Path) -> dict[str, Any] | None:
        files = _find_case_files(case_dir)
        if not files:
            return None
        drawing, step = files
        cid = case_dir.name

        async with sem:
            print(f"[{cid}] Запуск обработки...")
            gt_file = gt_dir / f"{cid}.json"
            cand_file = cand_dir / f"{cid}.json"
            judge_file = judge_dir / f"{cid}.json"

            if not gt_file.exists():
                gt_rep = await run_full_pipeline(
                    job_id=f"gt_{cid}",
                    case_name=cid,
                    drawing_path=drawing,
                    step_path=step,
                    work_dir=output_path / "tmp_gt" / cid,
                    model=gt_model,
                )
                gt_file.write_text(json.dumps(gt_rep, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                gt_rep = json.loads(gt_file.read_text(encoding="utf-8"))

            if not cand_file.exists():
                cand_rep = await run_full_pipeline(
                    job_id=f"cand_{cid}",
                    case_name=cid,
                    drawing_path=drawing,
                    step_path=step,
                    work_dir=output_path / "tmp_cand" / cid,
                    model=agent_model,
                )
                cand_file.write_text(json.dumps(cand_rep, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                cand_rep = json.loads(cand_file.read_text(encoding="utf-8"))

            if not judge_file.exists():
                verdict = await judge_reports(gt_rep, cand_rep, output_path / "tmp_judge" / cid)
                judge_file.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                verdict = json.loads(judge_file.read_text(encoding="utf-8"))

            gt_tot = max(1, int(verdict.get("gt_total", 1)))
            el_rec = round(int(verdict.get("matched_elements", 0)) / gt_tot * 100, 2)
            meas_acc = round(int(verdict.get("matched_measurements", 0)) / gt_tot * 100, 2)
            stat_acc = round(int(verdict.get("matched_statuses", 0)) / gt_tot * 100, 2)

            print(f"[{cid}] Готово -> Элементы: {el_rec}%, Измерения: {meas_acc}%, Статусы: {stat_acc}%")
            return {
                "case_id": cid,
                "gt_elements": gt_tot,
                "matched_elements": verdict.get("matched_elements", 0),
                "matched_measurements": verdict.get("matched_measurements", 0),
                "matched_statuses": verdict.get("matched_statuses", 0),
                "element_recall_pct": el_rec,
                "measurement_accuracy_pct": meas_acc,
                "status_agreement_pct": stat_acc,
                "gt_mismatch_rate_pct": round(
                    100.0 - float(gt_rep.get("summary", {}).get("match_rate_percent", 0)), 2
                ),
                "agent_mismatch_rate_pct": round(
                    100.0 - float(cand_rep.get("summary", {}).get("match_rate_percent", 0)), 2
                ),
            }

    tasks = [process_one(c) for c in cases]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    valid: list[dict[str, Any]] = []
    errors: list[str] = []
    for c, res in zip(cases, raw_results):
        if isinstance(res, Exception):
            errors.append(f"{c.name}: {res}")
        elif res is not None:
            valid.append(res)

    n = max(1, len(valid))
    summary = {
        "total_processed": len(valid),
        "failed_count": len(errors),
        "gt_model": gt_model,
        "agent_model": agent_model,
        "avg_element_recall_pct": round(sum(r["element_recall_pct"] for r in valid) / n, 2),
        "avg_measurement_accuracy_pct": round(sum(r["measurement_accuracy_pct"] for r in valid) / n, 2),
        "avg_status_agreement_pct": round(sum(r["status_agreement_pct"] for r in valid) / n, 2),
        "avg_gt_mismatch_rate_pct": round(sum(r["gt_mismatch_rate_pct"] for r in valid) / n, 2),
        "avg_agent_mismatch_rate_pct": round(sum(r["agent_mismatch_rate_pct"] for r in valid) / n, 2),
        "errors": errors,
        "cases": valid,
    }

    (output_path / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Отчёт по тестированию агента сверки 2D-чертежей и 3D CAD-моделей",
        "",
        f"- **Эталонная модель (Ground Truth):** `{gt_model}`",
        f"- **Проверяемая модель агента:** `{agent_model}`",
        f"- **Обработано примеров:** {len(valid)} (ошибок: {len(errors)})",
        "",
        "## Сводные метрики качества",
        "| Метрика | Значение |",
        "| :--- | :---: |",
        f"| Полнота извлечения элементов (Element Recall) | **{summary['avg_element_recall_pct']}%** |",
        f"| Точность вычисленных 3D-измерений | **{summary['avg_measurement_accuracy_pct']}%** |",
        f"| Совпадение статусов (Match / Mismatch / Partial) | **{summary['avg_status_agreement_pct']}%** |",
        f"| Средний процент расхождений (Эталон) | **{summary['avg_gt_mismatch_rate_pct']}%** |",
        f"| Средний процент расхождений (Наш агент) | **{summary['avg_agent_mismatch_rate_pct']}%** |",
    ]
    (output_path / "report_for_mentor.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary

if __name__ == "__main__":
    env_dataset = os.environ.get("CAD_DATASET_DIR")
    dataset_dir = (
        Path(env_dataset)
        if env_dataset
        else PROJECT_ROOT / "test_data" / "comparison" / "golden_traces"
    )
    asyncio.run(run_benchmark(dataset_dir=dataset_dir, limit=1))
