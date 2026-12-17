from __future__ import annotations

import argparse
import csv
import json
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from harness import DEFAULT_VLM_MODEL, MATCH_TOLERANCE_MM, run_harness, save_report


def find_case_files(case_dir: Path) -> tuple[Path, Path] | None:
    """Ищет 2D-чертёж (drawing.png) и 3D-модель (.step/.stp) внутри кейса."""
    sub = case_dir / "inputs" if (case_dir / "inputs").exists() else case_dir
    images = list(sub.glob("*.png")) + list(sub.glob("*.jpg")) + list(sub.glob("*.jpeg"))
    steps = (
        list(sub.glob("*.step")) + list(sub.glob("*.stp"))
        + list(sub.glob("*.STEP")) + list(sub.glob("*.STP"))
    )
    if not images or not steps:
        return None
    drawing = next((p for p in images if "drawing" in p.name.lower()), images[0])
    step = next(
        (s for s in steps if "model" in s.name.lower() or "candidate" in s.name.lower()),
        steps[0],
    )
    return drawing, step


def process_case(case_dir: Path, model: str, tol: float, out_dir: Path) -> dict[str, Any] | None:
    files = find_case_files(case_dir)
    if files is None:
        return None
    drawing, step = files
    cid = case_dir.name
    report = run_harness(drawing, step, model=model, tol=tol, case_name=cid)
    save_report(report, out_dir / "cases" / cid, write_md=True, write_csv=True)
    s = report["summary"]
    return {
        "case_id": cid,
        "total_components": s["total_components"],
        "matched_components": s["matched_components"],
        "component_match_pct": s["component_match_pct"],
        "total_measurements": s["total_measurements"],
        "matched_measurements": s["matched_measurements"],
        "measurement_match_pct": s["measurement_match_pct"],
    }

def remeasure_case(case_dir: Path, tol: float, out_dir: Path) -> dict[str, Any] | None:
    """Пересчёт Шага 2+3 по уже сохранённой декомпозиции (без вызова VLM)."""
    files = find_case_files(case_dir)
    if files is None:
        return None
    drawing, step = files
    cid = case_dir.name
    existing = out_dir / "cases" / cid / "report.json"
    if not existing.exists():
        return None
    old = json.loads(existing.read_text(encoding="utf-8"))
    decomposition = old.get("step_1_decomposition")
    if not decomposition:
        return None
    model = old.get("model_used") or DEFAULT_VLM_MODEL
    report = run_harness(drawing, step, model=model, tol=tol, case_name=cid, decomposition=decomposition)
    save_report(report, out_dir / "cases" / cid, write_md=True, write_csv=True)
    s = report["summary"]
    return {
        "case_id": cid,
        "total_components": s["total_components"],
        "matched_components": s["matched_components"],
        "component_match_pct": s["component_match_pct"],
        "total_measurements": s["total_measurements"],
        "matched_measurements": s["matched_measurements"],
        "measurement_match_pct": s["measurement_match_pct"],
    }



def _avg(results: list[dict[str, Any]], key: str) -> float:
    n = max(1, len(results))
    return round(sum(r[key] for r in results) / n, 2)


def build_summary(results: list[dict[str, Any]], errors: list[dict[str, str]], model: str, gt_model: str | None) -> dict[str, Any]:
    return {
        "total_processed": len(results),
        "failed_count": len(errors),
        "model": model,
        "gt_model": gt_model,
        "tolerance_mm": MATCH_TOLERANCE_MM,
        "avg_component_match_pct": _avg(results, "component_match_pct"),
        "avg_measurement_match_pct": _avg(results, "measurement_match_pct"),
        "errors": errors,
        "cases": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark: прогон Harness по датасету 2D/3D кейсов")
    ap.add_argument("--dataset", default="dataset_clean/dataset_clean")
    ap.add_argument("--out", default="harness_results")
    ap.add_argument("--limit", type=int, default=None, help="ограничить число кейсов (для быстрого теста)")
    ap.add_argument("--model", default=DEFAULT_VLM_MODEL, help="VLM-модель для Шага 1 (декомпозиция 2D)")
    ap.add_argument("--gt-model", default=None, help="если задана — дополнительно генерирует Ground Truth этой моделью и запускает evaluator")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--tol", type=float, default=MATCH_TOLERANCE_MM)
    ap.add_argument("--remeasure", action="store_true", help="пересчитать Шаг 2+3 по сохранённым декомпозициям (без вызова VLM)")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    out = Path(args.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)

    cases = sorted([p for p in dataset.iterdir() if p.is_dir()])
    if args.limit:
        cases = cases[: args.limit]
    print(f"Датасет: {dataset} -> {len(cases)} кейсов (limit={args.limit})")

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def run(case_dir: Path) -> tuple[str, dict[str, Any] | None, str | None]:
        try:
            if args.remeasure:
                return case_dir.name, remeasure_case(case_dir, args.tol, out), None
            return case_dir.name, process_case(case_dir, args.model, args.tol, out), None
        except Exception as exc:  # noqa: BLE001
            return case_dir.name, None, f"{exc}\n{traceback.format_exc(limit=3)}"

    if args.concurrency <= 1:
        for c in cases:
            cid, r, err = run(c)
            if r is not None:
                results.append(r)
                print(f"[{cid}] comps {r['matched_components']}/{r['total_components']}, "
                      f"meas {r['matched_measurements']}/{r['total_measurements']}")
            elif err:
                errors.append({"case_id": cid, "error": err})
                print(f"[{cid}] ОШИБКА: {err}")
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(run, c): c for c in cases}
            for fut in as_completed(futs):
                cid, r, err = fut.result()
                if r is not None:
                    results.append(r)
                    print(f"[{cid}] comps {r['matched_components']}/{r['total_components']}")
                elif err:
                    errors.append({"case_id": cid, "error": err})
                    print(f"[{cid}] ОШИБКА: {err}")

    summary = build_summary(results, errors, args.model, args.gt_model)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "total_components", "matched_components", "component_match_pct",
                    "total_measurements", "matched_measurements", "measurement_match_pct"])
        for r in results:
            w.writerow([r["case_id"], r["total_components"], r["matched_components"], r["component_match_pct"],
                        r["total_measurements"], r["matched_measurements"], r["measurement_match_pct"]])

    print(f"\nИтого: обработано {len(results)}, ошибок {len(errors)}. Сводка -> {out / 'summary.json'}")

    if args.gt_model:
        print(f"\nГенерация Ground Truth моделью {args.gt_model} ...")
        (out / "gt").mkdir(parents=True, exist_ok=True)
        for c in cases:
            files = find_case_files(c)
            if files is None:
                continue
            drawing, step = files
            cid = c.name
            if (out / "gt" / f"{cid}.json").exists():
                continue
            try:
                rep = run_harness(drawing, step, model=args.gt_model, tol=args.tol, case_name=cid)
                (out / "gt" / f"{cid}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[{cid}] GT готов")
            except Exception as exc:  # noqa: BLE001
                print(f"[{cid}] GT ОШИБКА: {exc}")

        from evaluator import evaluate, render_evaluation_markdown
        eval_report = evaluate(out / "gt", out / "cases", tol=args.tol)
        (out / "evaluation.json").write_text(json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "evaluation.md").write_text(render_evaluation_markdown(eval_report), encoding="utf-8")
        print(f"Оценка сохранена -> {out / 'evaluation.json'}")


if __name__ == "__main__":
    main()


