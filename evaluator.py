from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from harness import MATCH_TOLERANCE_MM

# --- Грубая классификация компонентов для сопоставления GT и кандидата ---
HOLE = "hole"
BOSS = "boss"
FILLET = "fillet"
CHAMFER = "chamfer"
SLOT = "slot"
LINEAR = "linear"
OVERALL = "overall"
UNKNOWN = "unknown"

_TYPE_MAP = {
    "hole": HOLE, "bore": HOLE, "отверстие": HOLE, "расточка": HOLE,
    "boss": BOSS, "cylinder": BOSS, "shaft": BOSS, "pin": BOSS, "stud": BOSS,
    "journal": BOSS, "вал": BOSS, "выступ": BOSS, "буртик": BOSS, "бобышка": BOSS,
    "fillet": FILLET, "round": FILLET, "radius": FILLET, "скругление": FILLET, "галтель": FILLET,
    "chamfer": CHAMFER, "bevel": CHAMFER, "фаска": CHAMFER,
    "slot": SLOT, "groove": SLOT, "pocket": SLOT, "keyway": SLOT, "notch": SLOT,
    "cutout": SLOT, "паз": SLOT, "канавка": SLOT, "прорезь": SLOT, "шлиц": SLOT,
    "linear": LINEAR, "distance": LINEAR, "step": LINEAR, "offset": LINEAR, "уступ": LINEAR,
    "overall": OVERALL, "gauge": OVERALL, "габарит": OVERALL,
}
_DIM_MAP = {
    "diameter": BOSS,
    "radius": FILLET,
    "fillet": FILLET,
    "chamfer": CHAMFER,
    "linear": LINEAR,
    "angle": CHAMFER,
}


def _components_of(report: dict[str, Any]) -> list[dict[str, Any]]:
    return report.get("components") or report.get("items") or []


def _class_of(comp: dict[str, Any]) -> str:
    ct = (comp.get("component_type") or comp.get("dim_type") or "").lower()
    if ct in _TYPE_MAP:
        return _TYPE_MAP[ct]
    if ct in _DIM_MAP:
        return _DIM_MAP[ct]
    name = (comp.get("name") or comp.get("element_name") or "").lower()
    for key, cls in _TYPE_MAP.items():
        if key in name:
            return cls
    return UNKNOWN


def _primary_nominal(comp: dict[str, Any]) -> float | None:
    dims = comp.get("dimensions")
    if dims:
        for d in dims:
            if d.get("nominal_mm") is not None:
                return float(d["nominal_mm"])
    for key in ("nominal_2d_mm", "nominal_mm"):
        v = comp.get(key)
        if v is not None:
            return float(v)
    return None


def _dims_nominal(comp: dict[str, Any]) -> list[float]:
    dims = comp.get("dimensions")
    if dims:
        return [float(d["nominal_mm"]) for d in dims if d.get("nominal_mm") is not None]
    v = _primary_nominal(comp)
    return [v] if v is not None else []


def _best_candidate(gt_comp: dict[str, Any], cand_comps: list[dict[str, Any]], tol: float) -> tuple[dict[str, Any] | None, int | None]:
    gt_cls = _class_of(gt_comp)
    gt_nom = _primary_nominal(gt_comp)

    best_idx: int | None = None
    best_key: tuple[float, float] | None = None
    for i, c in enumerate(cand_comps):
        c_cls = _class_of(c)
        c_nom = _primary_nominal(c)
        cls_ok = (gt_cls == UNKNOWN or c_cls == UNKNOWN or gt_cls == c_cls)
        if gt_nom is not None and c_nom is not None:
            diff = abs(gt_nom - c_nom)
        elif gt_nom is None and c_nom is None:
            diff = 0.0
        else:
            diff = 1e9
        key = (0.0 if cls_ok else 1.0, diff)
        if best_key is None or key < best_key:
            best_key = key
            best_idx = i

    if best_idx is None:
        return None, None
    c = cand_comps[best_idx]
    c_cls = _class_of(c)
    c_nom = _primary_nominal(c)
    cls_ok = (gt_cls == UNKNOWN or c_cls == UNKNOWN or gt_cls == c_cls)
    if not cls_ok:
        return None, None
    if gt_nom is not None and c_nom is not None and abs(gt_nom - c_nom) > tol:
        return None, None
    return c, best_idx


def _match_dims(gt_dims: list[float], cand_dims: list[float], tol: float) -> int:
    used = [False] * len(cand_dims)
    matched = 0
    for g in gt_dims:
        best_j: int | None = None
        best_diff: float | None = None
        for j, c in enumerate(cand_dims):
            if used[j]:
                continue
            diff = abs(g - c)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_j = j
        if best_j is not None and best_diff is not None and best_diff <= tol:
            used[best_j] = True
            matched += 1
    return matched


def _summary_pct(report: dict[str, Any], key: str) -> float | None:
    s = report.get("summary") or {}
    if key in s and s[key] is not None:
        return round(float(s[key]), 2)
    return None

def evaluate_case(gt_report: dict[str, Any], cand_report: dict[str, Any], tol: float) -> dict[str, Any]:
    gt_comps = _components_of(gt_report)
    cand_comps = _components_of(cand_report)

    remaining = list(cand_comps)
    matched_elements = 0
    matched_measurements = 0
    gt_measurements = 0
    pairs: list[dict[str, Any]] = []

    for gt_c in gt_comps:
        gt_dims = _dims_nominal(gt_c)
        gt_measurements += len(gt_dims)

        best, best_idx = _best_candidate(gt_c, remaining, tol)
        if best is None:
            pairs.append({
                "gt_id": gt_c.get("id") or gt_c.get("element_name") or "",
                "candidate_id": None,
                "element_matched": False,
                "measurements_matched": 0,
                "measurements_total": len(gt_dims),
            })
            continue

        remaining.pop(best_idx)
        cand_dims = _dims_nominal(best)
        m_matched = _match_dims(gt_dims, cand_dims, tol)
        matched_elements += 1
        matched_measurements += m_matched
        pairs.append({
            "gt_id": gt_c.get("id") or gt_c.get("element_name") or "",
            "candidate_id": best.get("id") or best.get("element_name") or "",
            "element_matched": True,
            "measurements_matched": m_matched,
            "measurements_total": len(gt_dims),
        })

    gt_tot = max(1, len(gt_comps))
    gt_meas_tot = max(1, gt_measurements)
    return {
        "gt_elements": len(gt_comps),
        "candidate_elements": len(cand_comps),
        "matched_elements": matched_elements,
        "element_recall_pct": round(matched_elements / gt_tot * 100, 2),
        "gt_measurements": gt_measurements,
        "matched_measurements": matched_measurements,
        "measurement_agreement_pct": round(matched_measurements / gt_meas_tot * 100, 2),
        "gt_component_match_pct": _summary_pct(gt_report, "component_match_pct") or _summary_pct(gt_report, "match_rate_percent"),
        "candidate_component_match_pct": _summary_pct(cand_report, "component_match_pct") or _summary_pct(cand_report, "match_rate_percent"),
        "pairs": pairs,
    }


def evaluate(gt_dir: Path | str, cand_dir: Path | str, tol: float = MATCH_TOLERANCE_MM) -> dict[str, Any]:
    gt_dir = Path(gt_dir)
    cand_dir = Path(cand_dir)
    details: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for f in sorted(gt_dir.glob("*.json")):
        cid = f.stem
        cand_f = cand_dir / f"{cid}.json"
        if not cand_f.exists():
            continue
        try:
            gt = json.loads(f.read_text(encoding="utf-8"))
            cand = json.loads(cand_f.read_text(encoding="utf-8"))
            d = evaluate_case(gt, cand, tol)
            d["case_id"] = cid
            details.append(d)
        except Exception as exc:  # noqa: BLE001
            errors.append({"case_id": cid, "error": str(exc)})

    n = max(1, len(details))
    avg = lambda k: round(sum(d[k] for d in details) / n, 2)
    return {
        "total_cases": len(details),
        "tolerance_mm": tol,
        "avg_element_recall_pct": avg("element_recall_pct"),
        "avg_measurement_agreement_pct": avg("measurement_agreement_pct"),
        "errors": errors,
        "details": details,
    }

def render_evaluation_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# Оценка качества агента сверки (GT vs Candidate)",
        "",
        f"- **Всего кейсов:** {rep['total_cases']}",
        f"- **Допуск сопоставления:** ±{rep['tolerance_mm']} мм",
        "",
        "## Сводные метрики",
        "| Метрика | Значение |",
        "| :--- | :---: |",
        f"| Полнота извлечения элементов (Element Recall) | **{rep['avg_element_recall_pct']}%** |",
        f"| Совпадение измерений (Measurement Agreement) | **{rep['avg_measurement_agreement_pct']}%** |",
        "",
        "## Детализация по кейсам",
        "| Кейс | GT эл. | Найдено | Recall % | GT изм. | Совпало | Agreement % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in rep["details"]:
        lines.append(
            f"| {d['case_id']} | {d['gt_elements']} | {d['matched_elements']} | {d['element_recall_pct']} | "
            f"{d['gt_measurements']} | {d['matched_measurements']} | {d['measurement_agreement_pct']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluator: сравнение Ground Truth и отчёта агента")
    ap.add_argument("--gt", required=True, help="директория с эталонными отчётами (JSON)")
    ap.add_argument("--candidate", required=True, help="директория с отчётами агента (JSON)")
    ap.add_argument("--out", default="evaluation.json")
    ap.add_argument("--tol", type=float, default=MATCH_TOLERANCE_MM)
    args = ap.parse_args()

    rep = evaluate(args.gt, args.candidate, tol=args.tol)
    out_path = Path(args.out)
    out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    out_path.with_suffix(".md").write_text(render_evaluation_markdown(rep), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "details"}, ensure_ascii=False, indent=2))
    print("Оценка сохранена:", args.out)


