# Shinera AR Lab

Browser-based nail instance segmentation and rendering research. V0.4 uses raw YOLOv8-seg ONNX outputs with ONNX Runtime Web. No backend or server GPU is required.

## Run

```sh
npm start
npm test
```

Open http://localhost:4200. Select a trusted nail-specific ONNX model and an image, or enable camera access on localhost/HTTPS. Match the input resolution to the model export. Model weights are not included; verify provenance and redistribution rights separately.

Deployment target: `https://ar.shinera.ir` via Coolify, Docker and Nginx. See DEPLOY.md after the baseline is imported.

This is an experimental engine; real model accuracy and mobile performance remain unverified.
