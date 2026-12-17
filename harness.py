from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from backend.cad_engine import CadEngine

load_dotenv()

# --- Конфигурация ---
MATCH_TOLERANCE_MM = float(os.environ.get("CAD_MATCH_TOL_MM", "0.5"))
DEFAULT_VLM_MODEL = os.environ.get("CAD_VLM_MODEL", "opencode/nemotron-3.5-super-vl-free")

STATUS_RU = {
    "matched": "Совпало",
    "mismatch": "Расхождение",
    "missing": "Отсутствует",
    "extra_in_3d": "Лишний в 3D",
}

_TYPE_RU = {
    "hole": "отверстие",
    "boss": "бобышка/выступ",
    "fillet": "скругление",
    "chamfer": "фаска",
}

# --- ШАГ 1. Промпт декомпозиции 2D-чертежа на компоненты ---
DECOMPOSE_2D_PROMPT = '''Ты — инженер-технолог по нормоконтролю.
Разбей 2D-чертёж детали на отдельные геометрические компоненты и выпиши для каждого все указанные на чертеже размеры.

Верни СТРОГО валидный JSON (без markdown-обёртки и пояснений до/после):

{
  "is_valid_engineering_drawing": true,
  "part_name": "<название детали>",
  "components": [
    {
      "id": "c1",
      "component_type": "<hole | boss | fillet | chamfer | slot | linear | overall>",
      "name": "<краткое название, например: центральное отверстие Ø12 H7>",
      "raw_text": "<точная надпись с чертежа, например: Ø12 H7>",
      "dimensions": [
        {"dim_type": "<diameter | radius | linear | angle>", "nominal_mm": <число или null>, "tolerance": "<допуск или null>"}
      ]
    }
  ]
}

Правила (строго):
- component_type: hole (отверстие), boss (наружный цилиндр/выступ/вал), fillet (скругление/галтель/радиус), chamfer (фаска), slot (паз/канавка/прорезь), linear (линейный размер/уступ/толщина/положение), overall (габаритный размер детали).
- Соответствие component_type -> dim_type (НЕ нарушай):
  * hole, boss -> dim_type="diameter";
  * fillet -> dim_type="radius";
  * chamfer -> dim_type="linear" (катет, например 1.6) и/или "angle" (например 45);
  * slot, linear, overall -> dim_type="linear".
- НЕ ставь dim_type="diameter" у overall/linear/slot; НЕ ставь dim_type="angle" у linear/overall.
- Позиционные размеры (положение отверстия от торца, от оси до кромки, межосевое расстояние, половина ширины) выписывай как component_type="linear" с dim_type="linear" и числовым nominal_mm.
- Выписывай ВСЕ размеры с чертежа, включая габариты, допуски и углы. Не пропускай мелкие фаски и скругления.
- Если на изображении НЕ машиностроительный чертёж — верни {"is_valid_engineering_drawing": false, "part_name": null, "components": []}.
'''


def _find_opencode_bin() -> str:
    for name in ("opencode-cli", "opencode"):
        found = shutil.which(name)
        if found:
            return found

    roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
        Path(os.environ.get("ProgramFiles", "C:\\Program Files")),
        Path(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)")),
        Path(os.environ.get("APPDATA", "")),
    ]
    patterns = [
        "*opencode*/**/opencode-cli.exe",
        "*OpenCode*/**/opencode-cli.exe",
        "*opencode*/**/opencode.exe",
        "ai.opencode.desktop/resources/opencode-cli.exe",
        "ai.opencode.desktop/cli/**/opencode-cli.exe",
    ]
    for root in roots:
        if not root.exists():
            continue
        for pattern in patterns:
            for match in sorted(root.glob(pattern)):
                return str(match)
    raise FileNotFoundError("Не найден исполняемый файл OpenCode CLI (opencode-cli.exe).")


def _extract_json_block(text: str) -> dict[str, Any]:
    raw = text.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Модель вернула ответ без JSON:\n{raw[:400]}")
    return json.loads(raw[start : end + 1])


def _call_opencode(model: str, files: list[Path], prompt: str, timeout: int = 600) -> dict[str, Any]:
    opencode_bin = _find_opencode_bin()
    oc_model = os.environ.get("OPENCODE_MODEL") or (model if "/" in model else DEFAULT_VLM_MODEL)
    oc_timeout = int(os.environ.get("OPENCODE_TIMEOUT", str(timeout)))

    work_dir = Path(tempfile.mkdtemp(prefix="cad_harness_"))
    prompt_file = work_dir / "_prompt_task.txt"
    try:
        prompt_file.write_text(prompt, encoding="utf-8")

        cmd = [opencode_bin, "run", "-m", oc_model]
        for f in files:
            cmd.extend(["-f", str(Path(f).resolve())])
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
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

# --- ШАГ 2. Поиск и замер компонентов в 3D-модели (детерминированно, OCP) ---


def _axis_plane_distances(report3d: dict[str, Any]) -> list[tuple[float, dict[str, Any]]]:
    """Расстояния «ось цилиндра/отверстия ↔ параллельная плоскость» (позиционные размеры)."""
    planes = [f for f in report3d["all_faces"] if f["type"] == "plane" and not f.get("is_oblique")]
    out: list[tuple[float, dict[str, Any]]] = []
    for g in report3d["grouped_cylinders"]:
        d = g["axis_dir"]
        A = g["axis_origin_mm"]
        for p in planes:
            n = p["normal"]
            P0 = p["point_mm"]
            dot = abs(d[0] * n[0] + d[1] * n[1] + d[2] * n[2])
            if dot > 0.05:  # ось не параллельна плоскости
                continue
            dist = abs((A[0] - P0[0]) * n[0] + (A[1] - P0[1]) * n[1] + (A[2] - P0[2]) * n[2])
            if dist < 0.001:
                continue
            axis = "X" if abs(n[0]) > 0.9 else ("Y" if abs(n[1]) > 0.9 else "Z")
            out.append((round(dist, 4), {
                "axis": axis, "source": "axis_to_plane",
                "face_id": p["id"], "diameter_mm": g["diameter_mm"],
            }))
    return out


def _axis_axis_distances(report3d: dict[str, Any]) -> list[tuple[float, dict[str, Any]]]:
    """Межосевые расстояния между параллельными цилиндрами/отверстиями."""
    cyls = report3d["grouped_cylinders"]
    out: list[tuple[float, dict[str, Any]]] = []
    for i in range(len(cyls)):
        for j in range(i + 1, len(cyls)):
            d1, d2 = cyls[i]["axis_dir"], cyls[j]["axis_dir"]
            if abs(d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) < 0.999:
                continue
            A1, A2 = cyls[i]["axis_origin_mm"], cyls[j]["axis_origin_mm"]
            dx, dy, dz = A2[0] - A1[0], A2[1] - A1[1], A2[2] - A1[2]
            cx = dy * d1[2] - dz * d1[1]
            cy = dz * d1[0] - dx * d1[2]
            cz = dx * d1[1] - dy * d1[0]
            dist = (cx * cx + cy * cy + cz * cz) ** 0.5
            if dist < 0.001:
                continue
            out.append((round(dist, 4), {
                "source": "axis_to_axis",
                "face_ids": cyls[i]["face_ids"] + cyls[j]["face_ids"],
            }))
    return out


def _linear_candidates(report3d: dict[str, Any]) -> list[tuple[float, dict[str, Any]]]:
    """Полный пул линейных кандидатов: грани, габариты, полуразмеры, оси."""
    vals = [(d["distance_mm"], d) for d in report3d["computed_linear_dimensions"]]
    o = report3d["overall_dimensions_mm"]
    vals += [
        (o["dx"], {"axis": "X", "source": "overall"}),
        (o["dy"], {"axis": "Y", "source": "overall"}),
        (o["dz"], {"axis": "Z", "source": "overall"}),
    ]
    for d in report3d["computed_linear_dimensions"]:
        if d["relation"] == "opposite_walls":
            vals.append((round(d["distance_mm"] / 2, 4), {"axis": d["axis"], "source": "half_wall"}))
    vals += [
        (round(o["dx"] / 2, 4), {"axis": "X", "source": "half_overall"}),
        (round(o["dy"] / 2, 4), {"axis": "Y", "source": "half_overall"}),
        (round(o["dz"] / 2, 4), {"axis": "Z", "source": "half_overall"}),
    ]
    vals += _axis_plane_distances(report3d)
    vals += _axis_axis_distances(report3d)
    return vals


def _get_candidates(component_type: str, dim_type: str, report3d: dict[str, Any]) -> list[tuple[float, dict[str, Any]]]:
    """Возвращает список (значение_мм, метаданные) кандидатов нужного класса в 3D.

    Приоритет отдаётся типу размера (dim_type), тип компонента уточняет класс.
    """
    ct = (component_type or "").lower()
    dt = (dim_type or "").lower()

    holes = [g for g in report3d["grouped_cylinders"] if g["role"] == "bore_or_hole"]
    bosses = [g for g in report3d["grouped_cylinders"] if g["role"] == "outer_cylinder_or_boss"]
    all_cyl = holes + bosses
    cf = report3d["chamfers_and_fillets"]

    if dt == "diameter":
        if ct in ("hole",):
            pool = holes
        elif ct in ("boss", "cylinder", "shaft", "pin", "stud", "journal"):
            pool = bosses
        else:
            pool = all_cyl
        return [(g["diameter_mm"], {"face_ids": g["face_ids"]}) for g in pool]

    if dt == "radius":
        vals: list[tuple[float, dict[str, Any]]] = []
        for face in report3d["all_faces"]:
            if face["type"] == "torus":
                vals.append((face["minor_radius_mm"], {"face_id": face["id"]}))
        for g in all_cyl:
            vals.append((g["radius_mm"], {"face_ids": g["face_ids"]}))
        return vals

    if dt == "angle":
        return [
            (f["angle_deg"], {"face_id": f.get("id"), "angle_deg": f.get("angle_deg")})
            for f in cf["chamfers"] if f.get("angle_deg") is not None
        ]

    if ct in ("slot", "groove", "pocket", "keyway", "notch", "cutout", "recess"):
        return [
            (d["distance_mm"], d)
            for d in report3d["computed_linear_dimensions"]
            if d["relation"] == "opposite_walls"
        ]
    if ct in ("overall", "gauge", "envelope"):
        o = report3d["overall_dimensions_mm"]
        return [(o["dx"], {"axis": "X"}), (o["dy"], {"axis": "Y"}), (o["dz"], {"axis": "Z"})]
    return _linear_candidates(report3d)


def _effective_tol(nominal: float | None, dim_type: str, base_tol: float) -> float:
    if nominal is None:
        return base_tol
    if dim_type == "angle":
        return max(base_tol, 3.0)  # допуск на углы в градусах
    return base_tol


def _normalize_dimensions(component: dict[str, Any]) -> list[dict[str, Any]]:
    dims = component.get("dimensions") or []
    if not dims:
        nominal = component.get("nominal_mm") or component.get("nominal_2d_mm")
        if nominal is not None:
            dims = [{
                "dim_type": component.get("dim_type") or "linear",
                "nominal_mm": nominal,
                "tolerance": component.get("tolerance"),
            }]
    return dims


def measure_component(component: dict[str, Any], report3d: dict[str, Any], tol: float) -> dict[str, Any]:
    ctype = component.get("component_type") or "linear"
    dims = _normalize_dimensions(component)
    dim_results: list[dict[str, Any]] = []

    for d in dims:
        nominal = d.get("nominal_mm")
        dt = d.get("dim_type") or "linear"
        res: dict[str, Any] = {
            "dim_type": dt,
            "nominal_mm": nominal,
            "tolerance": d.get("tolerance"),
            "measured_mm": None,
            "delta_mm": None,
            "dim_status": "missing",
            "evidence": [],
        }
        if nominal is None:
            res["dim_status"] = "not_verifiable"
            dim_results.append(res)
            continue

        cands = _get_candidates(ctype, dt, report3d)
        if not cands:
            dim_results.append(res)
            continue

        best_val, best_meta = min(cands, key=lambda c: abs(c[0] - nominal))
        delta = round(best_val - nominal, 4)
        res["measured_mm"] = round(best_val, 4)
        res["delta_mm"] = delta
        if best_meta.get("face_ids"):
            res["evidence"] = best_meta["face_ids"]
        elif best_meta.get("face_id"):
            res["evidence"] = [best_meta["face_id"]]
        eff_tol = _effective_tol(nominal, dt, tol)
        res["dim_status"] = "matched" if abs(delta) <= eff_tol else "mismatch"
        dim_results.append(res)

    present = any(r["dim_status"] in ("matched", "mismatch") for r in dim_results)
    if not dim_results or not present:
        status = "missing"
    elif all(r["dim_status"] == "matched" for r in dim_results):
        status = "matched"
    else:
        status = "mismatch"

    primary = dim_results[0] if dim_results else {}
    evidence = sorted({f for r in dim_results for f in r.get("evidence", [])})

    return {
        "id": component.get("id") or "",
        "component_type": ctype,
        "name": component.get("name") or "",
        "raw_text": component.get("raw_text") or component.get("drawing_requirement") or "",
        "dimensions": dim_results,
        "status": status,
        "nominal_2d_mm": primary.get("nominal_mm"),
        "measured_3d_mm": primary.get("measured_mm"),
        "delta_mm": primary.get("delta_mm"),
        "evidence_faces": evidence,
    }


def _collect_3d_elements(report3d: dict[str, Any]) -> list[dict[str, Any]]:
    """Инвентарь самостоятельных 3D-элементов: отверстия, бобышки, фаски, скругления.

    Плоскости и линейные размеры намеренно не включаются — это вспомогательная
    геометрия, а не элемент комплектности детали.
    """
    elements: list[dict[str, Any]] = []
    for g in report3d.get("grouped_cylinders", []):
        ctype = "hole" if g.get("role") == "bore_or_hole" else "boss"
        elements.append({
            "type": ctype,
            "size_mm": g.get("diameter_mm"),
            "dim_type": "diameter",
            "face_ids": list(g.get("face_ids", [])),
        })
    cf = report3d.get("chamfers_and_fillets", {})
    for f in cf.get("fillets", []):
        elements.append({
            "type": "fillet",
            "size_mm": f.get("radius_mm"),
            "dim_type": "radius",
            "face_ids": [f["id"]],
        })
    for f in cf.get("chamfers", []):
        # Учитываем только конические фаски (настоящие фаски); наклонные
        # вспомогательные плоскости отбрасываем как «мусор».
        if f.get("type") != "cone":
            continue
        elements.append({
            "type": "chamfer",
            "size_mm": f.get("angle_deg"),
            "dim_type": "angle",
            "face_ids": [f["id"]],
        })
    return elements


def _find_extra_in_3d(report3d: dict[str, Any], used_face_ids: set[str]) -> list[dict[str, Any]]:
    """Оставшиеся несопоставленные 3D-элементы — «лишние» относительно чертежа."""
    used = used_face_ids or set()
    extras: list[dict[str, Any]] = []
    for el in _collect_3d_elements(report3d):
        if not el["face_ids"]:
            continue
        if any(f in used for f in el["face_ids"]):
            continue
        extras.append(el)
    return extras

# --- ШАГ 3. Формирование итоговой таблицы и метрик ---


def _pct(x: int, base: int) -> float:
    return round(x / base * 100, 2) if base else 0.0


def _size_label(dim_type: str, size: float | None) -> str:
    if size is None:
        return ""
    if dim_type == "diameter":
        return f"Ø{size:g}"
    if dim_type == "radius":
        return f"R{size:g}"
    if dim_type == "angle":
        return f"{size:g}°"
    return f"{size:g}"


def _build_extra_item(idx: int, el: dict[str, Any]) -> dict[str, Any]:
    """Формирует строку «лишний в 3D» для итоговой таблицы (2D-размер отсутствует)."""
    ctype = el["type"]
    dim_type = el["dim_type"]
    size = el["size_mm"]
    label = _size_label(dim_type, size).strip()
    name = f"Лишний в 3D: {_TYPE_RU.get(ctype, ctype)}"
    if label:
        name += f" {label}"
    measured = round(size, 4) if size is not None else None
    faces = list(el["face_ids"])
    return {
        "id": f"x{idx}",
        "component_type": ctype,
        "name": name,
        "raw_text": "—",
        "dimensions": [{
            "dim_type": dim_type,
            "nominal_mm": None,
            "tolerance": None,
            "measured_mm": measured,
            "delta_mm": None,
            "dim_status": "extra_in_3d",
            "evidence": faces,
        }],
        "status": "extra_in_3d",
        "nominal_2d_mm": None,
        "measured_3d_mm": measured,
        "delta_mm": None,
        "evidence_faces": faces,
    }


def build_report(
    case_name: str,
    model: str,
    tol: float,
    decomposition: dict[str, Any],
    report3d: dict[str, Any],
    measured: list[dict[str, Any]],
    extra_in_3d: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    extra_in_3d = extra_in_3d or []
    extra_items = [_build_extra_item(i, el) for i, el in enumerate(extra_in_3d, 1)]
    items = measured + extra_items

    total = len(measured)
    matched = sum(1 for m in measured if m["status"] == "matched")
    mismatched = sum(1 for m in measured if m["status"] == "mismatch")
    missing = sum(1 for m in measured if m["status"] == "missing")
    extra_count = len(extra_items)

    total_meas = sum(len(m["dimensions"]) for m in measured)
    matched_meas = sum(
        1 for m in measured for d in m["dimensions"] if d["dim_status"] == "matched"
    )

    # Комплектность оценивается по объединению «2D-требования + лишние 3D-элементы»,
    # поэтому лишние элементы снижают итоговый процент совпадения.
    completeness_total = total + extra_count
    summary = {
        "total_components": total,
        "matched_components": matched,
        "mismatched_components": mismatched,
        "missing_components": missing,
        "extra_in_3d_components": extra_count,
        "component_match_pct": _pct(matched, completeness_total),
        "total_measurements": total_meas,
        "matched_measurements": matched_meas,
        "measurement_match_pct": _pct(matched_meas, total_meas),
    }

    return {
        "schema_version": "harness-v1",
        "case_name": case_name,
        "model_used": model,
        "tolerance_mm": tol,
        "step_1_decomposition": decomposition,
        "step_2_3d_summary": {
            "overall_dimensions_mm": report3d["overall_dimensions_mm"],
            "volume_mm3": report3d["volume_mm3"],
            "total_faces": report3d["total_faces"],
            "grouped_cylinders": report3d["grouped_cylinders"],
            "chamfers_and_fillets": report3d["chamfers_and_fillets"],
            "computed_linear_dimensions": report3d["computed_linear_dimensions"],
        },
        "summary": summary,
        "components": items,
    }


def _fmt(v: Any) -> str:
    return "—" if v is None else f"{v:g}"


def _fmt_delta(v: Any) -> str:
    return "—" if v is None else f"{v:+.4f}"


def _status_ru(status: str) -> str:
    return STATUS_RU.get(status, status)


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# Отчёт сверки 2D-чертежа и 3D-модели — {report['case_name']}",
        "",
        f"- **Модель (VLM):** `{report['model_used']}`",
        f"- **Допуск сравнения:** ±{report['tolerance_mm']} мм",
        "",
        "## Сводка по детали",
        "| Показатель | Значение |",
        "| :--- | :---: |",
        f"| Всего компонентов (2D) | **{s['total_components']}** |",
        f"| Совпало компонентов | **{s['matched_components']} ({s['component_match_pct']}%)** |",
        f"| Расхождений | {s['mismatched_components']} |",
        f"| Отсутствует в 3D | {s['missing_components']} |",
        f"| Лишних в 3D (нет на чертеже) | {s.get('extra_in_3d_components', 0)} |",
        f"| Всего измерений | {s['total_measurements']} |",
        f"| Совпало измерений | **{s['matched_measurements']} ({s['measurement_match_pct']}%)** |",
        "",
        "## Таблица сверки",
        "| # | Компонент | Тип | Чертёж (2D) | Номинал | 3D | Δ | Статус | Грани |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for i, m in enumerate(report["components"], 1):
        lines.append(
            f"| {i} | {m['name']} | {m['component_type']} | {m['raw_text']} | "
            f"{_fmt(m['nominal_2d_mm'])} | {_fmt(m['measured_3d_mm'])} | {_fmt_delta(m['delta_mm'])} | "
            f"{_status_ru(m['status'])} | {', '.join(m['evidence_faces'])} |"
        )
    return "\n".join(lines) + "\n"


def render_csv(report: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["ID", "Компонент", "Тип", "Чертёж (2D)", "Номинал (мм)", "3D (мм)", "Δ (мм)", "Статус", "Грани"])
    for m in report["components"]:
        w.writerow([
            m["id"], m["name"], m["component_type"], m["raw_text"],
            _fmt(m["nominal_2d_mm"]), _fmt(m["measured_3d_mm"]), _fmt_delta(m["delta_mm"]),
            _status_ru(m["status"]), ", ".join(m["evidence_faces"]),
        ])
    return buf.getvalue()


def save_report(report: dict[str, Any], out_dir: Path, write_md: bool = True, write_csv: bool = True) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if write_md:
        (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    if write_csv:
        (out_dir / "report.csv").write_text(render_csv(report), encoding="utf-8", newline="")
    return out_dir / "report.json"

# --- Публичное API Harness ---


def decompose_2d(drawing_path: Path | str, model: str = DEFAULT_VLM_MODEL, timeout: int = 600) -> dict[str, Any]:
    """ШАГ 1. VLM-декомпозиция 2D-чертежа на компоненты."""
    decomposition = _call_opencode(model, [Path(drawing_path)], DECOMPOSE_2D_PROMPT, timeout)
    if decomposition.get("is_valid_engineering_drawing") is False:
        raise ValueError("VLM-контроль: изображение не является машиностроительным чертежом.")
    return decomposition


def measure_components_3d(
    step_path: Path | str,
    decomposition: dict[str, Any],
    tol: float = MATCH_TOLERANCE_MM,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """ШАГ 2. Загрузка STEP и замер компонентов по списку из Шага 1.

    Возвращает (report3d, measured, extra_in_3d), где extra_in_3d — 3D-элементы
    (отверстия/бобышки/фаски/скругления), которые не были сопоставлены ни одному
    компоненту с чертежа.
    """
    engine = CadEngine(step_path)
    report3d = engine.build_full_3d_report()
    components = decomposition.get("components") or []
    measured = [measure_component(c, report3d, tol) for c in components]

    used_face_ids = {f for m in measured for f in m.get("evidence_faces", [])}
    extra_in_3d = _find_extra_in_3d(report3d, used_face_ids)
    return report3d, measured, extra_in_3d


def run_harness(
    drawing_path: Path | str,
    step_path: Path | str,
    model: str = DEFAULT_VLM_MODEL,
    tol: float | None = None,
    case_name: str | None = None,
    decomposition: dict[str, Any] | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    """Строгий 3-этапный цикл: декомпозиция -> замер в 3D -> отчёт.

    Если `decomposition` передан явно — Шаг 1 (VLM) пропускается (удобно для тестов).
    """
    tol = MATCH_TOLERANCE_MM if tol is None else tol
    drawing = Path(drawing_path)
    step = Path(step_path)
    case_name = case_name or step.stem

    if decomposition is None:
        decomposition = decompose_2d(drawing, model=model, timeout=timeout)

    report3d, measured, extra_in_3d = measure_components_3d(step, decomposition, tol)
    return build_report(case_name, model, tol, decomposition, report3d, measured, extra_in_3d)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Harness: сверка одной детали 2D -> 3D")
    ap.add_argument("--drawing", required=True)
    ap.add_argument("--step", required=True)
    ap.add_argument("--model", default=DEFAULT_VLM_MODEL)
    ap.add_argument("--out", default="harness_single")
    ap.add_argument("--tol", type=float, default=MATCH_TOLERANCE_MM)
    args = ap.parse_args()

    rep = run_harness(args.drawing, args.step, model=args.model, tol=args.tol)
    out = save_report(rep, Path(args.out))
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print("Отчёт:", out)



