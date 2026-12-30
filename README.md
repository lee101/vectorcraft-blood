# VectorCraft Blood

Pure Blood 0.0.24 vector art engine, SVG 1.1 importer/exporter, antialiased scanline rasterizer, and CLI inspired by `craft-suite/vectorcraft`.

## Capabilities & Architecture

- **Zero FFI / Zero Ambient Network**: `caps: [.Fs, .Env, .Stdio]` only.
- **`src/path.blood`**: `Point`, `Rect`, `Affine` transforms, `PathCmd` (`MoveTo`, `LineTo`, `QuadTo`, `CubicTo`, `Close`), `VectorPath`, De Casteljau flattening, bounds, primitives (`rect`, `rounded_rect`, `ellipse`, `polygon`, `star`), and SVG `d` parser/serializer.
- **`src/doc.blood`**: `Rgba`, `GradientStop`, `Paint` (Solid, LinearGradient, RadialGradient), `LineCap`, `LineJoin`, `FillRule`, `StrokeStyle`, `ShapeNode`, `Artboard`, `VectorDoc` (`@derive(std.Json)`), alignment/distribution helpers, and bounded `EditHistory` undo/redo.
- **`src/raster.blood`**: Antialiased 4x4 supersampled scanline vector rasterizer (`NonZero` & `EvenOdd` winding rules, polyline stroke expansion with caps/joins/dashes, linear & radial gradients, sRGB alpha compositing) plus pure-Blood PNG (CRC32 + Adler32 stored deflate) and PPM encoders.
- **`src/svg.blood`**: Clean SVG 1.1 exporter (`<defs>` gradients, layer groups, transforms, strokes/dashes) and SVG subset importer (`<rect>`, `<circle>`, `<ellipse>`, `<line>`, `<polygon>`, `<path d="...">`).
- **`src/ai.blood`**: OpenPaths / ManifoldGen / Netwrck AI vectorize (`image.vectorize`) and art generation (`image.generate`) hooks with `@derive(std.Json)` + `std.json.encode`, zero-ambient-network `AiHttp` service, `ConsentLedger`, and trailing-slash endpoint normalization.
- **`src/scenes.blood` & `src/main.blood`**: 6 deterministic showcase scenes and CLI (`--self-test-ui`, `--export-svg`, `--render`, `--bench`, `--help`).

## Usage

```bash
blood check
blood test
blood lint
blood run -- --self-test-ui
blood run -- --export-svg --scene geometric-badge --out badge.svg
blood run -- --render --scene radial-solar --out solar.png
blood run -- --bench
uv run visualbench/compare.py
```
