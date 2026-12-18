# Manufacturing guide

Status: **starting-point settings, not validated on a printer.** Nothing in this guide
has been printed and measured by the repository authors. Run the quality checks in
[quality_control.md](quality_control.md) on your own first batch before relying on it.

## 1. Choose a construction

| | Monolithic (default) | Flat-panel |
|---|---|---|
| Files | `models/monolithic/single/cube-X.3mf` | `models/flat-panel/single/cube-X_plate-N.3mf` |
| What is printed | one hollow cube with flush black inlays | six plates per cube, glued together |
| Marker margin | 5 mm white on every face | 5 mm on top/bottom; on the side faces 3 mm top and bottom (±X) or on all sides (±Y) |
| Assembly | none | glue six plates; joint not yet validated |
| Efficiency | one part per cube, long print | many small parts, packs flat on the bed |

Use monolithic unless you need the flat-panel bed efficiency. Both have the same
marker IDs, dictionary and face order.

## 2. Materials and printer

* White PLA for the body, black PLA for the inlays. Both are separate 3MF objects named
  `... BODY (WHITE)` and `... ARUCO INLAYS (BLACK)`, with base materials `White PLA` and
  `Black PLA`. Assign the filaments in your slicer.
* A multi-material unit (AMS, MMU or similar) is needed for automatic colour change.
  With a single-nozzle printer you can pause at the layer where the inlays start and change
  filament by hand, but the layer heights must line up (see below).
* The inlays are 0.6 mm deep, so the inlay starts 0.6 mm below the outer surface.

## 3. Slicer checks

* **Import:** open the 3MF in your slicer. You should see two objects per cube with the
  names above. *Compatibility with ELEGOO Slicer, OrcaSlicer and Flashforge Flash Studio has
  not been tested.* Check the import yourself before printing.
* **Layer height:** pick a layer height that divides 0.6 mm evenly so the inlay starts on a
  layer boundary: 0.2 mm (3 layers) or 0.15 mm (4 layers) are good choices. 0.3 mm (2 layers)
  also works but gives coarser marker edges.
* **Orientation:** the monolithic cube prints with its `-Z` marker face on the bed, as in the
  existing RobotEd prototype. The bottom marker is the one most likely to be affected by the
  first layer, so check it after printing. Flat-panel plates print with the outer (marker)
  face on the bed.
* **Walls and top/bottom layers:** the cube is a closed shell with an empty interior. The
  walls are 2 mm (five 0.4 mm perimeters), so use at least 4 wall loops and 4 top/bottom
  layers. Infill inside the cavity is not generated, because the cavity is open space in the
  model.
* **Supports:** should not be needed for either construction. Check the preview for overhangs
  at the pocket edges.
* **Seams and elephant foot:** keep seams away from the marker faces if your slicer allows it,
  and avoid elephant-foot compensation on the marker face. It shifts the first layer.

Settings values above are starting points. They have not been validated on a specific printer.

## 4. Mass

The hollow monolithic cube has a geometric estimate of **about 21.5 g** at the nominal PLA
density of 1.24 g/cm³ (`mass_estimate_g` in the JSON metadata). This is the volume of the
printed solids only. It ignores supports, purge, brim and the slicer's exact wall count.
**It is not a measured mass.** Weigh the first printed cube and record the value in your
QC sheet. The 20–30 g target is only met if the printed walls match the model.

## 5. Flat-panel assembly

The plates are designed so that the four edges of each cube are owned by exactly one plate,
and the plates do not overlap. Top and bottom plates are 40 x 40 mm. The ±X plates are
40 x 36 mm and the ±Y plates are 36 x 36 mm. Each plate is 2 mm thick.

* Glue the plates with a PLA-compatible adhesive, such as cyanoacrylate, to the
  inside edges of the joint.
* The assembled cube has not been physically built or measured. Check its outer dimensions
  and squareness (quality_control.md section 1) before using it.
* On the side faces the white margin is reduced to 3 mm where the plate is shortened: top and
  bottom on ±X plates, and all four sides on ±Y plates. Verify that the markers are read at your
  operating distance (quality_control.md section 3).

## 6. Regenerating files

```bash
pip install -e ".[cad]"
roboted-aruco generate --out models/monolithic                       # default
roboted-aruco generate --out models/flat-panel --construction flat-panel
roboted-aruco generate --config my_range.json --out build --sets three,six
roboted-aruco markers --out markers                                    # marker PNGs only
```

Output names: `single/cube-X.*` for one cube, `set-three/` and `set-six/` for sets. Sets that
do not fit one 256 x 256 mm bed are split into `_plate-N` files. Each plate has 10 mm gaps.
