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
