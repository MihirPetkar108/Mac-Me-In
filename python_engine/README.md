# Bundled macOS face engine

The macOS app packages this Python engine as a self-contained PyInstaller
directory in `MyApp.app/Contents/Resources/FaceEngine`. The package includes
the Python runtime, the existing recognition code, native dependencies, and
the ArcFace and MediaPipe models. App launch and registration do not need the
repository checkout or a separately installed Python runtime.

## Build prerequisites

From the repository root, create or update the engine environment once:

```sh
python3 -m venv python_engine/venv
python_engine/venv/bin/python -m pip install -r python_engine/requirements-build.txt
```

Then build `MyApp` in Xcode. Its `Bundle FaceEngine` build phase runs
`tools/build_macos_engine.sh`, skips packaging when its inputs have not changed,
and signs the app bundle after the engine is copied in. The Python dependencies
and models are never downloaded at app runtime. The bundled helper uses a
helper-only `disable-library-validation` entitlement because the Python.org
runtime framework has a different signing team; its Python modules and native
dependencies remain inside the signed app bundle.

## User data

Registration images and embeddings stay under
`~/Library/Application Support/Mac-Me-In`. The build phase does not package
the engine's local `data` directory.

The engine can still be run from the checkout for development with
`python_engine/venv/bin/python python_engine/main.py`.

## Recognition pipeline

In the app, AVFoundation owns one background capture session. Apple Vision runs
face rectangle detection, tracks observations between periodic detections, and
extracts eye, nose, and outer-lip regions. Swift converts those face-local,
lower-left-origin coordinates into source-image pixels. It sends each JPEG and
the five source points to the long-lived Python process. Python applies the
existing ArcFace affine transform, 112 × 112 resize, RGB conversion,
normalization, ONNX inference, embedding comparison, and configured thresholds.
Frames are requested one at a time, so the pipe cannot accumulate stale frames.

Vision exposes feature regions rather than MediaPipe's exact landmark indices.
The current mapping estimates the corresponding eye corners, nose point, and
outer lip corners. That mapping can shift alignment and therefore must be
validated against existing enrollment samples before relying on it for an
authentication deployment. Set `MAC_ME_NATIVE_VISION=0` in the app's launch
environment to use the MediaPipe detector on the same native camera frames as a
fallback. Development mode continues using MediaPipe and OpenCV capture without
an OpenCV preview window.

For a same-frame comparison, set `MAC_ME_BENCHMARK_DETECTORS=1`,
`MAC_ME_BENCHMARK_CONDITION` (for example `front-lit-front-facing`), and
`MAC_ME_BENCHMARK_EXPECTED_USER` in the app's environment. The benchmark logs
face-count agreement, ArcFace embedding cosine, decision agreement, and
correctness against the supplied expected user. It intentionally runs both
detectors and is for validation only. The app also logs camera startup, Vision
latency, ArcFace startup, engine startup, round-trip latency, and process CPU /
peak-memory measurements.

ONNX Runtime has an official Objective-C API usable from Swift with a bridging
header, and its Core ML execution provider can use Apple hardware acceleration.
The current ArcFace session remains in Python so both camera paths use the same
inference and normalization implementation while Vision landmark compatibility
is measured. Moving it to Swift should follow comparison against existing
embeddings and a signed-app packaging review of the Runtime framework.
