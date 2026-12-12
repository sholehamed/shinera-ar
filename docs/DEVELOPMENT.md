# Development plan

- ST-01: Import V0.4 YOLO baseline, documentation and tests.
- ST-02: CI syntax, unit tests and container health smoke test.
- ST-03: Coolify deployment over HTTPS.
- ST-04: Verify actual nail model input/output contract, provenance and license; test whole hand, partial hand and single nail.
- ST-05: Measure latency and memory on desktop and midrange mobile; evaluate WebGPU and tracking.
- ST-06: Improve nail masks and natural rendering.
- ST-07: Reference-design transfer and integration into Shinera.

Keep model artifacts and secrets out of the public repository. All model accuracy and latency claims must distinguish synthetic fixtures from real devices and images. Work through PRs and green CI before merging. Record material changes in CHANGELOG.md.

## ST-06/07 implementation
Unified nail-mask rendering contract: raw YOLO instance masks and TFLite binary semantic foreground components. TFLite components may merge when touching; confidence is mean foreground probability, not detection confidence. Source candidates: https://github.com/ferrikrisdiantoro/nail-color-studio (weights 3.42 MB and 5.78 MB; redistribution permission unverified). Test local files first. U-Net, Mirage, smaller YOLO adapters and training remain separate steps, not implemented. Baseline mobile inference measured 6420 ms; compare identical photo and device, record runtime and resolution. No server inference.
