# Generated models: standard product range

These files are generated from `configs/product_range.json` (monolithic) and
`configs/product_range_flat_panel.json` (flat-panel). Do not edit them by hand. Regenerate:

```bash
roboted-aruco generate --out models/monolithic
roboted-aruco generate --out models/flat-panel --construction flat-panel
```

| Path | Contents |
|---|---|
| `monolithic/single/cube-X.{3mf,step,json}` | one hollow 40 mm cube per letter A–F |
| `monolithic/single/stl/` | separate STL per body and inlay |
| `monolithic/set-three/` | cubes A, B, C on one bed |
| `monolithic/set-six/` | cubes A–F on one bed |
| `flat-panel/single/` | six plates per cube, outer face down |
| `flat-panel/set-*/` | sets, split over `_plate-N` files where the bed is full |

Each `*.json` lists the cube's marker IDs, face normals, axes and exact corners in the
cube-centred frame. The `set-*.json` files list every cube in the set.

Status: CAD-derived. Nothing here has been printed, sliced or measured. The mass value
(about 21.5 g) is a geometric estimate. See [docs/manufacturing.md](../docs/manufacturing.md).
