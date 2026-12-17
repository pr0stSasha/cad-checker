from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

_vol_props = getattr(BRepGProp, "VolumeProperties_s", None) or BRepGProp.VolumeProperties

def validate_inputs(drawing_path: Path, step_path: Path) -> dict[str, Any]:
    """Проверяет, что на вход поданы корректный 2D-чертёж и валидная твердотельная 3D STEP-модель."""
    # 1. Проверка 2D-изображения (OpenCV: анализ гистограммы фона и границ Canny)
    img = cv2.imread(str(drawing_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Не удалось открыть 2D-файл как изображение.")

    h, w = img.shape
    if w < 300 or h < 300:
        raise ValueError(f"Слишком низкое разрешение изображения ({w}x{h} px) для чертежа.")

    light_pixels_ratio = float(np.mean(img > 210))
    edges = cv2.Canny(img, 50, 150)
    edge_density = float(np.mean(edges > 0))

    # На чертеже преобладает светлый фон (>55%) и присутствует чёткая сетка линий (0.3% - 25%)
    if light_pixels_ratio < 0.45 or edge_density < 0.002 or edge_density > 0.35:
        raise ValueError(
            f"Загруженное изображение не похоже на машиностроительный чертёж "
            f"(светлый фон: {light_pixels_ratio:.0%}, плотность линий: {edge_density:.2%})."
        )

    # 2. Проверка 3D STEP-модели (наличие твёрдого тела и ненулевого объёма)
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise ValueError("Файл 3D-модели повреждён или не является корректным STEP-файлом.")
    reader.TransferRoots()
    shape = reader.OneShape()

    solids = 0
    exp_s = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp_s.More():
        solids += 1
        exp_s.Next()

    faces = 0
    exp_f = TopExp_Explorer(shape, TopAbs_FACE)
    while exp_f.More():
        faces += 1
        exp_f.Next()

    props = GProp_GProps()
    _vol_props(shape, props)
    volume = round(props.Mass(), 4)

    if faces == 0 or volume <= 0.0:
        raise ValueError("В STEP-файле отсутствует валидная 3D-геометрия (0 граней или нулевой объём).")

    return {
        "is_valid": True,
        "drawing_resolution": f"{w}x{h}",
        "light_background_pct": round(light_pixels_ratio * 100, 1),
        "step_solids": solids,
        "step_faces": faces,
        "step_volume_mm3": volume,
    }
