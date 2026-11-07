#!/bin/bash
set -euo pipefail

engine_root="$1"
destination="$2"
build_root="$3"
python="$4"
codesign_identity="${5:--}"

if [[ ! -x "$python" ]]; then
    echo "FaceEngine packaging needs the project Python environment at: $python" >&2
    echo "Install python_engine/requirements-build.txt into that environment, then rebuild." >&2
    exit 1
fi

if ! "$python" -m PyInstaller --version >/dev/null 2>&1; then
    echo "PyInstaller is missing from the project Python environment." >&2
    echo "Run: $python -m pip install -r '$engine_root/requirements-build.txt'" >&2
    exit 1
fi

mkdir -p "$(dirname "$destination")" "$build_root"
fingerprint_file="$build_root/FaceEngine.build-fingerprint"
fingerprint_tmp="$build_root/fingerprint-inputs.txt"

{
    "$python" --version
    "$python" -m pip freeze
    "$python" -m PyInstaller --version
    find "$engine_root/src" -type f -name '*.py' -print0 | sort -z | xargs -0 shasum -a 256
    shasum -a 256 \
        "$engine_root/face_engine_cli.py" \
        "$engine_root/main.py" \
        "$engine_root/register_face.py" \
        "$engine_root/generate_embeddings.py" \
        "$engine_root/requirements.txt" \
        "$engine_root/requirements-build.txt" \
        "$engine_root/tools/build_macos_engine.sh" \
        "$engine_root/tools/face_engine.entitlements.plist" \
        "$engine_root/models/arcface.onnx" \
        "$engine_root/src/vision_registration.py"
} > "$fingerprint_tmp"
fingerprint="$(shasum -a 256 "$fingerprint_tmp" | awk '{print $1}')"

if [[ -x "$destination/FaceEngine" && -f "$fingerprint_file" ]] && \
   [[ "$(cat "$fingerprint_file")" == "$fingerprint" ]]; then
    echo "FaceEngine bundle is current."
    exit 0
fi

rm -rf "$build_root/dist" "$build_root/work" "$build_root/spec" "$destination"
mkdir -p "$build_root/dist" "$build_root/work" "$build_root/spec"

PYINSTALLER_CONFIG_DIR="$build_root/config" PYTHONDONTWRITEBYTECODE=1 "$python" -m PyInstaller \
    --noconfirm \
    --clean \
    --onedir \
    --console \
    --name FaceEngine \
    --distpath "$build_root/dist" \
    --workpath "$build_root/work" \
    --specpath "$build_root/spec" \
    --codesign-identity "$codesign_identity" \
    --osx-entitlements-file "$engine_root/tools/face_engine.entitlements.plist" \
    --exclude-module matplotlib \
    --exclude-module mediapipe \
    --add-data "$engine_root/models:models" \
    "$engine_root/face_engine_cli.py"

mkdir -p "$destination"
ditto "$build_root/dist/FaceEngine" "$destination"
printf '%s\n' "$fingerprint" > "$fingerprint_file"
chmod 755 "$destination/FaceEngine"
echo "Bundled FaceEngine at $destination"
