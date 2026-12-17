from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape

_to_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
_to_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
_add_optimal = getattr(BRepBndLib, "AddOptimal_s", None) or BRepBndLib.AddOptimal
_surf_props = getattr(BRepGProp, "SurfaceProperties_s", None) or BRepGProp.SurfaceProperties
_vol_props = getattr(BRepGProp, "VolumeProperties_s", None) or BRepGProp.VolumeProperties


def _get_bbox(box: Bnd_Box) -> list[float]:
    pmin = box.CornerMin()
    pmax = box.CornerMax()
    return [
        round(pmin.X(), 4),
        round(pmin.Y(), 4),
        round(pmin.Z(), 4),
        round(pmax.X(), 4),
        round(pmax.Y(), 4),
        round(pmax.Z(), 4),
    ]


class CadEngine:
    def __init__(self, step_path: str | Path):
        self.step_path = Path(step_path)
        self.shape = self._load_step(self.step_path)
        self.faces_map: dict[str, TopoDS_Face] = {}
        self.faces_info: list[dict[str, Any]] = []
        self._extract_faces()

    @staticmethod
    def _load_step(path: Path) -> TopoDS_Shape:
        reader = STEPControl_Reader()
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise RuntimeError(f"Ошибка чтения STEP-файла: {path}")
        reader.TransferRoots()
        return reader.OneShape()

    def _extract_faces(self) -> None:
        explorer = TopExp_Explorer(self.shape, TopAbs_FACE)
        idx = 1
        while explorer.More():
            face = _to_face(explorer.Current())
            fid = f"F{idx}"
            self.faces_map[fid] = face

            surf = BRepAdaptor_Surface(face, True)
            stype = surf.GetType()

            props = GProp_GProps()
            _surf_props(face, props)
            area = round(props.Mass(), 4)

            box = Bnd_Box()
            _add_optimal(face, box, False, False)
            bbox = _get_bbox(box)

            info: dict[str, Any] = {
                "id": fid,
                "area_mm2": area,
                "bbox_mm": bbox,
                "extent_mm": [
                    round(bbox[3] - bbox[0], 4),
                    round(bbox[4] - bbox[1], 4),
                    round(bbox[5] - bbox[2], 4),
                ],
                "is_internal": face.Orientation() == TopAbs_REVERSED,
            }

            if stype == GeomAbs_Plane:
                pln = surf.Plane()
                loc = pln.Location()
                norm = pln.Axis().Direction()
                nx, ny, nz = round(norm.X(), 4), round(norm.Y(), 4), round(norm.Z(), 4)
                is_axis_aligned = (
                    (abs(abs(nx) - 1.0) < 1e-3 and abs(ny) < 1e-3 and abs(nz) < 1e-3)
                    or (abs(abs(ny) - 1.0) < 1e-3 and abs(nx) < 1e-3 and abs(nz) < 1e-3)
                    or (abs(abs(nz) - 1.0) < 1e-3 and abs(nx) < 1e-3 and abs(ny) < 1e-3)
                )
                info["type"] = "plane"
                info["point_mm"] = [round(loc.X(), 4), round(loc.Y(), 4), round(loc.Z(), 4)]
                info["normal"] = [nx, ny, nz]
                info["is_oblique"] = not is_axis_aligned

            elif stype == GeomAbs_Cylinder:
                cyl = surf.Cylinder()
                loc = cyl.Axis().Location()
                ax = cyl.Axis().Direction()
                r = round(cyl.Radius(), 4)
                info["type"] = "cylinder"
                info["radius_mm"] = r
                info["diameter_mm"] = round(r * 2, 4)
                info["axis_origin_mm"] = [round(loc.X(), 4), round(loc.Y(), 4), round(loc.Z(), 4)]
                info["axis_dir"] = [round(ax.X(), 4), round(ax.Y(), 4), round(ax.Z(), 4)]

            elif stype == GeomAbs_Cone:
                cone = surf.Cone()
                loc = cone.Axis().Location()
                ax = cone.Axis().Direction()
                info["type"] = "cone"
                info["ref_radius_mm"] = round(cone.RefRadius(), 4)
                info["cone_angle_deg"] = round(math.degrees(cone.SemiAngle()) * 2, 4)
                info["axis_origin_mm"] = [round(loc.X(), 4), round(loc.Y(), 4), round(loc.Z(), 4)]
                info["axis_dir"] = [round(ax.X(), 4), round(ax.Y(), 4), round(ax.Z(), 4)]

            elif stype == GeomAbs_Torus:
                tor = surf.Torus()
                info["type"] = "torus"
                info["major_radius_mm"] = round(tor.MajorRadius(), 4)
                info["minor_radius_mm"] = round(tor.MinorRadius(), 4)

            elif stype == GeomAbs_Sphere:
                sph = surf.Sphere()
                info["type"] = "sphere"
                info["radius_mm"] = round(sph.Radius(), 4)
                info["diameter_mm"] = round(sph.Radius() * 2, 4)

            else:
                info["type"] = "other"

            self.faces_info.append(info)
            idx += 1
            explorer.Next()

    def measure_distance(self, fid1: str, fid2: str) -> float | None:
        f1 = self.faces_map.get(fid1)
        f2 = self.faces_map.get(fid2)
        if f1 is None or f2 is None:
            return None
        dist = BRepExtrema_DistShapeShape(f1, f2)
        dist.Perform()
        return round(dist.Value(), 4) if dist.IsDone() else None

    def get_grouped_cylinders(self) -> list[dict[str, Any]]:
        cyls = [f for f in self.faces_info if f["type"] == "cylinder"]
        groups: list[dict[str, Any]] = []

        for c in cyls:
            placed = False
            for g in groups:
                same_r = abs(g["radius_mm"] - c["radius_mm"]) < 1e-3
                d1, d2 = g["axis_dir"], c["axis_dir"]
                same_dir = abs(d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) > 0.999
                if same_r and same_dir:
                    g["face_ids"].append(c["id"])
                    g["total_area_mm2"] = round(g["total_area_mm2"] + c["area_mm2"], 4)
                    placed = True
                    break
            if not placed:
                groups.append(
                    {
                        "role": "bore_or_hole" if c["is_internal"] else "outer_cylinder_or_boss",
                        "diameter_mm": c["diameter_mm"],
                        "radius_mm": c["radius_mm"],
                        "axis_dir": c["axis_dir"],
                        "axis_origin_mm": c["axis_origin_mm"],
                        "face_ids": [c["id"]],
                        "total_area_mm2": c["area_mm2"],
                    }
                )
        return groups

    def compute_linear_dimensions(self) -> list[dict[str, Any]]:
        planes = [f for f in self.faces_info if f["type"] == "plane" and not f.get("is_oblique")]
        results: list[dict[str, Any]] = []

        for i in range(len(planes)):
            p1, n1 = planes[i]["point_mm"], planes[i]["normal"]
            for j in range(i + 1, len(planes)):
                p2, n2 = planes[j]["point_mm"], planes[j]["normal"]
                dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
                if abs(abs(dot) - 1.0) > 1e-3:
                    continue
                # Расстояние между параллельными плоскостями по уравнению плоскости (O(1),
                # без тяжёлого BRepExtrema_DistShapeShape — критично для моделей со 100+ гранями).
                dist = abs(
                    (p1[0] - p2[0]) * n1[0]
                    + (p1[1] - p2[1]) * n1[1]
                    + (p1[2] - p2[2]) * n1[2]
                )
                if dist < 0.001:
                    continue

                axis = "X" if abs(n1[0]) > 0.9 else ("Y" if abs(n1[1]) > 0.9 else "Z")
                results.append(
                    {
                        "axis": axis,
                        "face_1": planes[i]["id"],
                        "face_2": planes[j]["id"],
                        "distance_mm": round(dist, 4),
                        "relation": "opposite_walls" if dot < 0 else "step_offset",
                    }
                )
        return results


    def detect_chamfers_and_fillets(self) -> dict[str, list[dict[str, Any]]]:
        # Скругления (галтели) — только торы; мелкие цилиндры больше не смешиваем с галтелями.
        fillets = [
            {"id": f["id"], "type": f["type"], "radius_mm": f.get("minor_radius_mm")}
            for f in self.faces_info
            if f["type"] == "torus"
        ]
        chamfers = [
            {
                "id": f["id"],
                "type": f["type"],
                "angle_deg": f.get("cone_angle_deg"),
                "normal": f.get("normal"),
            }
            for f in self.faces_info
            if f["type"] == "cone" or (f["type"] == "plane" and f.get("is_oblique"))
        ]
        return {"fillets": fillets, "chamfers": chamfers}

    def render_orthographic_views(self, out_dir: Path) -> dict[str, str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        views = {
            "view_xy": (gp_Dir(0, 0, 1), gp_Dir(1, 0, 0), "Проекция XY"),
            "view_xz": (gp_Dir(0, 1, 0), gp_Dir(1, 0, 0), "Проекция XZ"),
            "view_yz": (gp_Dir(1, 0, 0), gp_Dir(0, 1, 0), "Проекция YZ"),
        }
        saved: dict[str, str] = {}

        for key, (proj_dir, x_dir, title) in views.items():
            hlr = HLRBRep_Algo()
            hlr.Add(self.shape)
            ax2 = gp_Ax2(gp_Pnt(0, 0, 0), proj_dir, x_dir)
            hlr.Projector(HLRAlgo_Projector(ax2))
            hlr.Update()
            hlr.Hide()

            hlr_shapes = HLRBRep_HLRToShape(hlr)
            visible = hlr_shapes.VCompound()
            out_file = out_dir / f"{key}.png"

            fig, ax = plt.subplots(figsize=(5, 5), dpi=140)
            exp = TopExp_Explorer(visible, TopAbs_EDGE)
            has_edges = False
            while exp.More():
                edge = _to_edge(exp.Current())
                curve = BRepAdaptor_Curve(edge)
                u0, u1 = curve.FirstParameter(), curve.LastParameter()
                xs: list[float] = []
                ys: list[float] = []
                for k in range(25):
                    u = u0 + (u1 - u0) * k / 24.0
                    p = curve.Value(u)
                    xs.append(p.X())
                    ys.append(p.Y())
                ax.plot(xs, ys, color="#0f172a", linewidth=1.1)
                has_edges = True
                exp.Next()

            ax.set_aspect("equal")
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.set_title(title, fontsize=10)
            if not has_edges:
                ax.text(0.5, 0.5, "No edges", ha="center", va="center")
            fig.tight_layout()
            fig.savefig(out_file)
            plt.close(fig)
            saved[key] = str(out_file)

        return saved

    def build_full_3d_report(self, views_dir: Path | None = None) -> dict[str, Any]:
        box = Bnd_Box()
        _add_optimal(self.shape, box, False, False)
        bbox = _get_bbox(box)

        props = GProp_GProps()
        _vol_props(self.shape, props)

        report: dict[str, Any] = {
            "overall_bbox_mm": bbox,
            "overall_dimensions_mm": {
                "dx": round(bbox[3] - bbox[0], 4),
                "dy": round(bbox[4] - bbox[1], 4),
                "dz": round(bbox[5] - bbox[2], 4),
            },
            "volume_mm3": round(props.Mass(), 2),
            "total_faces": len(self.faces_info),
            "grouped_cylinders": self.get_grouped_cylinders(),
            "chamfers_and_fillets": self.detect_chamfers_and_fillets(),
            "computed_linear_dimensions": self.compute_linear_dimensions(),
            "all_faces": self.faces_info,
        }
        if views_dir is not None:
            report["rendered_views"] = self.render_orthographic_views(views_dir)
        return report


    def render_diff_overlay(self, items: list[dict[str, Any]], out_file: Path) -> str:
        """Генерирует схему 3D-модели с подсветкой расхождений (красный) и совпадений (зелёный)."""
        out_file.parent.mkdir(parents=True, exist_ok=True)
        mismatch_faces: dict[str, str] = {}
        matched_faces: set[str] = set()
        missing_notes: list[str] = []

        for it in items:
            st = it.get("status", "")
            fids = it.get("evidence_faces") or []
            label = f"{it.get('id', '')}: {it.get('drawing_requirement', '')}"
            if st in ("mismatch", "nominal_difference"):
                if fids:
                    for fid in fids:
                        mismatch_faces[fid] = label
                else:
                    missing_notes.append(f"❌ {label} — отсутствует в 3D")
            elif st in ("nominal_match", "partial"):
                matched_faces.update(fids)

        fig, ax = plt.subplots(figsize=(7, 6), dpi=150)

        # 1. Базовый серый контур всей детали в проекции XY
        hlr = HLRBRep_Algo()
        hlr.Add(self.shape)
        ax2 = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0))
        hlr.Projector(HLRAlgo_Projector(ax2))
        hlr.Update()
        hlr.Hide()
        visible = HLRBRep_HLRToShape(hlr).VCompound()

        exp = TopExp_Explorer(visible, TopAbs_EDGE)
        while exp.More():
            edge = _to_edge(exp.Current())
            curve = BRepAdaptor_Curve(edge)
            u0, u1 = curve.FirstParameter(), curve.LastParameter()
            xs = [curve.Value(u0 + (u1 - u0) * k / 24.0).X() for k in range(25)]
            ys = [curve.Value(u0 + (u1 - u0) * k / 24.0).Y() for k in range(25)]
            ax.plot(xs, ys, color="#94a3b8", linewidth=0.9, zorder=1)
            exp.Next()

        # 2. Подсветка совпавших (зелёный) и проблемных (красный) граней по их BBox и рёбрам
        labeled_boxes = 0
        for fid, face in self.faces_map.items():
            if fid not in mismatch_faces and fid not in matched_faces:
                continue
            is_bad = fid in mismatch_faces
            color = "#ef4444" if is_bad else "#10b981"
            lw = 2.2 if is_bad else 1.4

            f_exp = TopExp_Explorer(face, TopAbs_EDGE)
            while f_exp.More():
                edge = _to_edge(f_exp.Current())
                curve = BRepAdaptor_Curve(edge)
                u0, u1 = curve.FirstParameter(), curve.LastParameter()
                xs = [curve.Value(u0 + (u1 - u0) * k / 24.0).X() for k in range(25)]
                ys = [curve.Value(u0 + (u1 - u0) * k / 24.0).Y() for k in range(25)]
                ax.plot(xs, ys, color=color, linewidth=lw, zorder=3 if is_bad else 2)
                f_exp.Next()

            if is_bad and labeled_boxes < 6:
                box = Bnd_Box()
                _add_optimal(face, box, False, False)
                b = _get_bbox(box)
                cx, cy = (b[0] + b[3]) / 2.0, (b[1] + b[4]) / 2.0
                ax.annotate(
                    f"{mismatch_faces[fid]} [{fid}]",
                    xy=(cx, cy),
                    xytext=(cx + 4, cy + 4 + labeled_boxes * 3),
                    fontsize=7.5,
                    fontweight="bold",
                    color="#991b1b",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fee2e2", ec="#ef4444", lw=1),
                    arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1),
                    zorder=5,
                )
                labeled_boxes += 1

        if missing_notes:
            ax.text(
                0.02,
                0.02,
                "\n".join(missing_notes[:4]),
                transform=ax.transAxes,
                fontsize=7.5,
                color="#991b1b",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#ef4444", alpha=0.95),
                zorder=6,
            )

        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.set_title("Карта сверки 3D: Красный = Расхождения | Зелёный = Совпадает", fontsize=9.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_file)
        plt.close(fig)
        return str(out_file)
