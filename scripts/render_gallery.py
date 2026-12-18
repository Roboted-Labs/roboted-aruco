"""Render documentation images: marker atlas and shaded 3D views of the CAD models.

Needs the 'cad' extra (CadQuery brings VTK for offscreen rendering). Writes to docs/images/.

    python scripts/render_gallery.py
"""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import cv2
import numpy as np
import vtk
from vtkmodules.util import numpy_support

from roboted_aruco.batch import plan_plates
from roboted_aruco.config import CubeGeometry, ProductRange
from roboted_aruco.export import meshes_from_parts
from roboted_aruco.geometry import Part, build_cube_model
from roboted_aruco.markers import get_dictionary, render_marker

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
COLOURS = {"white": (0.93, 0.93, 0.90), "black": (0.10, 0.10, 0.11)}
FACE_NORMAL = {
    "+Z": (0, 0, 1),
    "-Z": (0, 0, -1),
    "+X": (1, 0, 0),
    "-X": (-1, 0, 0),
    "+Y": (0, 1, 0),
    "-Y": (0, -1, 0),
}


def marker_atlas(path: Path) -> None:
    product = ProductRange()
    dictionary = get_dictionary(product.geometry.dictionary)
    tile, pad = 150, 30
    rows = []
    for letter in product.letters():
        row = []
        for marker_id in product.ids_for(letter):
            img = np.full((tile + pad, tile), 255, np.uint8)
            m = cv2.resize(
                render_marker(dictionary, marker_id, 20),
                (tile - 20, tile - 20),
                interpolation=cv2.INTER_NEAREST,
            )
            img[10 : 10 + tile - 20, 10 : 10 + tile - 20] = m
            cv2.putText(
                img,
                f"{letter} id {marker_id}",
                (6, tile + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                0,
                1,
                cv2.LINE_AA,
            )
            row.append(cv2.copyMakeBorder(img, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(200, 200, 200)))
        rows.append(np.hstack(row))
    cv2.imwrite(str(path), np.vstack(rows))


def _actor(vertices: np.ndarray, triangles: np.ndarray, colour: tuple[float, float, float]) -> vtk.vtkActor:
    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(vertices.astype(np.float64), deep=True))
    cells = vtk.vtkCellArray()
    tri = np.hstack([np.full((len(triangles), 1), 3), triangles]).astype(np.int64).reshape(-1)
    cells.SetCells(len(triangles), numpy_support.numpy_to_vtkIdTypeArray(tri, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOff()
    normals.Update()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*colour)
    actor.GetProperty().SetSpecular(0.25)
    actor.GetProperty().SetSpecularPower(30)
    actor.GetProperty().SetAmbient(0.15)
    actor.GetProperty().SetDiffuse(0.85)
    return actor


def render_scene(
    parts: list[Part],
    path: Path,
    title: str,
    azimuth: float,
    elevation: float,
    size: tuple[int, int] = (900, 800),
) -> None:
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    for mesh in meshes_from_parts(parts):
        renderer.AddActor(_actor(mesh.vertices, mesh.triangles, COLOURS[mesh.material]))
    light = vtk.vtkLightKit()
    light.AddLightsToRenderer(renderer)
    renderer.ResetCamera()
    camera = renderer.GetActiveCamera()
    camera.Azimuth(azimuth)
    camera.Elevation(elevation)
    camera.SetViewUp(0, 0, 1)
    renderer.ResetCamera()
    camera.Zoom(0.9)
    text = vtk.vtkTextActor()
    text.SetInput(title)
    text.GetTextProperty().SetFontSize(18)
    text.GetTextProperty().SetColor(0.1, 0.1, 0.1)
    text.SetPosition(12, size[1] - 34)
    renderer.AddViewProp(text)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(*size)
    window.AddRenderer(renderer)
    window.Render()
    to_image = vtk.vtkWindowToImageFilter()
    to_image.SetInput(window)
    to_image.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(to_image.GetOutputPort())
    writer.Write()
    window.Finalize()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    marker_atlas(OUT / "marker_atlas.png")
    product = ProductRange()

    cube_a = build_cube_model(product, "A")
    render_scene(
        cube_a.units[0].oriented_parts(),
        OUT / "cube_A_monolithic.png",
        "Cube A - monolithic: white body, black inlays",
        azimuth=-35,
        elevation=25,
    )

    # Six-cube set as the batch planner lays it out on the 256 x 256 mm bed.
    units = [u for letter in "ABCDEF" for u in build_cube_model(product, letter).units]
    plates = plan_plates(units, 256.0, 10.0)
    set_parts = [p for plate in plates for p in plate.parts()]
    render_scene(
        set_parts, OUT / "set_six_on_bed.png", "Six-cube set (A-F) on the bed", azimuth=0, elevation=60
    )

    flat = build_cube_model(ProductRange(geometry=CubeGeometry(construction="flat-panel")), "A")
    exploded: list[Part] = []
    for unit in flat.units:
        face = unit.name.split(" - ")[1].split(" ")[0]
        offset = np.array(FACE_NORMAL[face], dtype=float) * 14.0
        for part in unit.parts:
            moved = part.shape.moved(cq.Location(cq.Vector(*offset)))
            exploded.append(Part(part.name, moved, part.material))
    render_scene(
        exploded,
        OUT / "cube_A_flat_panel_exploded.png",
        "Cube A - flat-panel plates, exploded",
        azimuth=-35,
        elevation=25,
    )
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
