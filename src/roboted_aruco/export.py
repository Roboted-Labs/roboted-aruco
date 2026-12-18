"""Mesh and file export: manifold 3MF with separate white/black objects, binary STL, STEP.

3MF is written directly (no extra dependency). Each :class:`Part` becomes one
object. The two base materials are ``White PLA`` and ``Black PLA`` so that
slicers can assign filament per object. Vertices are welded so every mesh is
closed; :func:`check_watertight` verifies that.
"""

from __future__ import annotations

import io
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import cadquery as cq
import numpy as np
from numpy.typing import NDArray

from roboted_aruco.geometry import Material, Part

LINEAR_TOLERANCE_MM = 0.01
ANGULAR_TOLERANCE_RAD = 0.1
MATERIAL_NAMES: dict[Material, str] = {"white": "White PLA", "black": "Black PLA"}
MATERIAL_COLOURS: dict[Material, str] = {"white": "#F4F4F0FF", "black": "#171717FF"}
MATERIAL_RGB: dict[Material, tuple[float, float, float]] = {
    "white": (0.96, 0.96, 0.94),
    "black": (0.09, 0.09, 0.09),
}


@dataclass(frozen=True)
class Mesh:
    name: str
    material: Material
    vertices: NDArray[np.float64]  # (n, 3) mm
    triangles: NDArray[np.int64]  # (m, 3) indices


def tessellate(shape: cq.Shape) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Triangulate a shape and weld coincident vertices so the mesh is shareable."""
    raw_vertices, raw_triangles = shape.tessellate(LINEAR_TOLERANCE_MM, ANGULAR_TOLERANCE_RAD)
    points = np.array([(v.x, v.y, v.z) for v in raw_vertices], dtype=np.float64)
    tris = np.array(raw_triangles, dtype=np.int64)
    # Weld on a 1 micron grid. Coincident corners from different faces collapse to one index.
    keys = np.round(points * 1000.0).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    welded_tris = inverse[tris]
    keep = (
        (welded_tris[:, 0] != welded_tris[:, 1])
        & (welded_tris[:, 1] != welded_tris[:, 2])
        & (welded_tris[:, 0] != welded_tris[:, 2])
    )
    welded_tris = welded_tris[keep]
    # Re-index vertices so only used ones remain.
    used, remap = np.unique(welded_tris, return_inverse=True)
    vertices = unique_keys[used].astype(np.float64) / 1000.0
    return vertices, np.asarray(remap).reshape(-1, 3).astype(np.int64)


def meshes_from_parts(parts: list[Part]) -> list[Mesh]:
    return [Mesh(p.name, p.material, *tessellate(p.shape)) for p in parts]


def edge_report(triangles: NDArray[np.int64]) -> tuple[int, int]:
    """Return ``(open_edges, pinch_edges)``.

    ``open_edges`` are edges used by one triangle only (holes). A closed solid has zero.
    ``pinch_edges`` are edges shared by more than two triangles. They occur where two
    black cells touch only along a corner line (diagonal neighbours in an ArUco
    pattern); the solids are still closed, but a strict 2-manifold check rejects them.
    """
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.count_nonzero(counts == 1)), int(np.count_nonzero(counts > 2))


def signed_volume(vertices: NDArray[np.float64], triangles: NDArray[np.int64]) -> float:
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def write_3mf(path: Path, meshes: list[Mesh], title: str) -> Path:
    """Write a 3MF package with one object per mesh and two base materials."""
    path.parent.mkdir(parents=True, exist_ok=True)
    materials_xml = "".join(
        f'<base name="{escape(MATERIAL_NAMES[m])}" displaycolor="{MATERIAL_COLOURS[m]}"/>'
        for m in ("white", "black")
    )
    index = {"white": 0, "black": 1}
    objects: list[str] = []
    for obj_id, mesh in enumerate(meshes, start=2):
        verts = "".join(f'<vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x, y, z in mesh.vertices)
        tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in mesh.triangles)
        objects.append(
            f'<object id="{obj_id}" name="{escape(mesh.name)}" type="model" '
            f'pid="1" pindex="{index[mesh.material]}">'
            f"<mesh><vertices>{verts}</vertices><triangles>{tris}</triangles></mesh></object>"
        )
    items = "".join(f'<item objectid="{obj_id}"/>' for obj_id in range(2, len(meshes) + 2))
    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f'<metadata name="Title">{escape(title)}</metadata>'
        f'<resources><basematerials id="1">{materials_xml}</basematerials>'
        + "".join(objects)
        + f"</resources><build>{items}</build></model>"
    ).encode("utf-8")

    content_types = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        b'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        b'<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        b"</Types>"
    )
    rels = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        b'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        b"</Relationships>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("3D/3dmodel.model", model_xml)
    path.write_bytes(buffer.getvalue())
    return path


def write_stl(path: Path, meshes: list[Mesh]) -> Path:
    """Binary STL with all meshes concatenated (use one file per part for separate exports)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    triangles = []
    for mesh in meshes:
        triangles.append(mesh.vertices[mesh.triangles])
    tri = np.concatenate(triangles, axis=0) if triangles else np.zeros((0, 3, 3))
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    record = np.zeros(len(tri), dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    record["n"] = normals
    record["v"] = tri
    with path.open("wb") as handle:
        handle.write(b"roboted-aruco binary STL".ljust(80, b" "))
        handle.write(struct.pack("<I", len(tri)))
        handle.write(record.tobytes())
    return path


def write_step(path: Path, parts: list[Part]) -> Path:
    """STEP assembly with one named, coloured product per part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    assembly = cq.Assembly(name=path.stem)
    for part in parts:
        r, g, b = MATERIAL_RGB[part.material]
        assembly.add(part.shape, name=part.name, color=cq.Color(r, g, b, 1.0))
    assembly.export(str(path))
    return path
