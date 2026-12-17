from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
from PIL import Image


def slice_drawing(drawing_path: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Нарезает чертёж на крупные перекрывающиеся зоны и выявленные OpenCV рамки видов/штампа."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    with Image.open(drawing_path) as img:
        w, h = img.size

        # 1. Базовые перекрывающиеся зоны высокого разрешения (верх, центр, низ)
        zones = [
            ("zone_top", (0, 0, w, int(h * 0.45)), "Верхняя зона чертежа (виды/разрезы)"),
            ("zone_mid", (0, int(h * 0.30), w, int(h * 0.75)), "Центральная зона чертежа"),
            ("zone_bottom", (0, int(h * 0.60), w, h), "Нижняя зона и основная надпись (штамп/допуски)"),
        ]
        for name, box, desc in zones:
            crop_path = out_dir / f"{name}.png"
            img.crop(box).save(crop_path)
            results.append({"name": name, "path": str(crop_path), "description": desc})

    # 2. Поиск крупных замкнутых контуров (штамп, таблицы, рамки разрезов) через OpenCV
    cv_img = cv2.imread(str(drawing_path), cv2.IMREAD_GRAYSCALE)
    if cv_img is not None:
        ih, iw = cv_img.shape
        _, thresh = cv2.threshold(cv_img, 200, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        box_idx = 1
        with Image.open(drawing_path) as img:
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                area_ratio = (cw * ch) / float(iw * ih)
                # Отбираем только значимые блоки (от 4% до 75% площади листа)
                if 0.04 <= area_ratio <= 0.75 and cw > 250 and ch > 180:
                    pad = 20
                    x0 = max(0, x - pad)
                    y0 = max(0, y - pad)
                    x1 = min(iw, x + cw + pad)
                    y1 = min(ih, y + ch + pad)
                    crop_path = out_dir / f"detected_block_{box_idx}.png"
                    img.crop((x0, y0, x1, y1)).save(crop_path)
                    results.append(
                        {
                            "name": f"detected_block_{box_idx}",
                            "path": str(crop_path),
                            "description": f"Выделенный блок чертежа ({cw}x{ch} px)",
                        }
                    )
                    box_idx += 1
                    if box_idx > 4:
                        break

    return results
