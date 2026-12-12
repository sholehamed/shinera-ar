# Development plan

- ST-01: Import V0.4 YOLO baseline, documentation and tests.
- ST-02: CI syntax, unit tests and container health smoke test.
- ST-03: Coolify deployment over HTTPS.
- ST-04: Verify actual nail model input/output contract, provenance and license; test whole hand, partial hand and single nail.
- ST-05: Measure latency and memory on desktop and midrange mobile; evaluate WebGPU and tracking.
- ST-06: Improve nail masks and natural rendering.
- ST-07: Reference-design transfer and integration into Shinera.

Keep model artifacts and secrets out of the public repository. All model accuracy and latency claims must distinguish synthetic fixtures from real devices and images. Work through PRs and green CI before merging. Record material changes in CHANGELOG.md.
