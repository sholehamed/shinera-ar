# Changelog

## V0.4 baseline
- Direct nail instance segmentation adapter for raw YOLOv8 ONNX outputs; no MediaPipe.
- Photo/camera input, independent masks, polish/debug modes, confidence and timing.
- Nginx container, health endpoint and local runtime/model loading options.
- Seven synthetic decoder/mask tests. Actual model and mobile performance not verified.


## V0.4.1
- Automatically read fixed square ONNX model input size (including 768x768); lock selector for fixed exports, allow dynamic size selection.
- Preview camera image before inference so a runtime error does not leave a blank canvas.
- Added regression tests for fixed, dynamic and invalid ONNX input metadata.

## V0.5.0 — Browser performance experiment
- Auto WebGPU session with explicit WASM fallback on initialization or inference failure; selectable CPU-only mode (reload model after switching).
- Cross-origin isolation headers enable up to four WASM threads on supported browsers.
- Reuse model input array and restrict mask rasterization/blending to nail bounding boxes; cache masks when changing color.
- Separate preprocessing, inference, decoding and render timing; reported max FPS excludes camera scheduling overhead.
- Same fixed input resolution and model weights; acceleration and real mobile speed still require device verification.

## V0.6 — Multi-engine studio
- Add TFLite semantic adapter and independent connected-component masks; preserve YOLO reference.
- Add responsive rose studio, model selector, timing dashboard, fixed-image benchmark (three samples, median).
- Candidate TFLite weights not bundled; compatibility and actual latency pending real-device test. Connected nails may merge.
