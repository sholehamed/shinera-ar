# Coolify deployment

- Repository: sholehamed/shinera-ar
- Branch: main (after CI passes and PR is merged)
- Build pack: Dockerfile
- Base directory: /
- Dockerfile location: /Dockerfile
- Exposed port: 80
- Domain: https://ar.shinera.ir
- Health check: GET /health on port 80
- DNS: A record for ar pointing to the VPS; wildcard may already cover this. Use DNS-only for initial TLS troubleshooting.

No backend or database is required. Model inference runs on the client. HTTPS is required for camera access outside localhost.

## Model and runtime

Model weights are deliberately not committed. Select a trusted raw YOLOv8-seg ONNX in the browser. A licensed hosted model may later be mounted at /usr/share/nginx/html/models/nail-seg.onnx. Fixed square input dimensions are now detected directly from ONNX metadata; dynamic models use the selected size. The current nail model requires 768x768.

The application first tries vendor/ort, then jsDelivr for onnxruntime-web@1.20.1. To self-host, copy the matching dist files and license into vendor/ort before building. Do not mix runtime versions.

## Local checks

Run npm test, then npm start. For Docker: docker build -t shinera-ar . ; docker run --rm -p 8080:80 shinera-ar . (omit the trailing period in docker run). Verify /health and /. Real inference and mobile camera acceptance require an actual model and HTTPS device tests.

## Performance experiment
Auto mode requests WebGPU when an adapter is available, with WASM fallback. CPU mode uses up to four WASM threads if the document is cross-origin isolated. Change engine then reload the model. Check `crossOriginIsolated` in the browser console if only one thread is reported. Nginx sends COOP/COEP headers; do not strip them in a proxy. Runtime 1.20.1 files must match the JS bundle (including the JSEP WASM files for WebGPU). No model or storage changes required. Real device timings are required before claiming speed improvements.

## Multi-engine studio
Existing model mount remains unchanged. Model profiles: nail-seg.onnx, deep_mobilenet.tflite, 256_Nail_Segmentation_MobileNetV2.tflite. Use local file picker for candidate weights unless redistribution permission is established; any file in the existing public models mount is downloadable. TFLite runtime is loaded lazily from local vendor/lite or pinned jsDelivr (TFJS 4.22.0 / tfjs-tflite 0.0.1-alpha.10); local files need tf.min.js, tf-tflite.min.js, and complete matching wasm directory. TFLite accepts single float32 NHWC RGB input, 0..1 normalization, stretch resize, and single-channel probability output. Real weights and browser performance not tested in CI. Select same fixed photo for model benchmarks; change model without changing photo; three samples report median, no accuracy score.
