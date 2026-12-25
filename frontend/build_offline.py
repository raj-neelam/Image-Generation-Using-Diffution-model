"""
Packs the models and the runtime into frontend/offline/, so index.html also
opens by double-click, without a server or an internet connection.

The published page does not use these files, and git ignores them. Run this
again after changing a model or one of the scripts listed below:

    python frontend/build_offline.py
"""

import base64
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "frontend", "offline")

RUNTIME = "frontend/vendor/onnxruntime/"
CODE = [   # joined, in this order, into one worker script
    RUNTIME + "ort.webgpu.min.js",
    "frontend/js/sampler.js",
    "frontend/js/engine.worker.js",
]
FILES = CODE + [
    RUNTIME + "ort-wasm-simd-threaded.asyncify.mjs",
    RUNTIME + "ort-wasm-simd-threaded.asyncify.wasm",
    "Models/face_noise_schedule.json",
    "Models/noise_schedule.json",
    "Models/ddpm_face_int8.onnx",
    "Models/ddpm_mnist_fp16.onnx",
]


def write(name, text):
    with open(os.path.join(OUT, name), "w", encoding="ascii", newline="\n") as f:
        f.write(text)


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    for i, name in enumerate(FILES):
        with open(os.path.join(ROOT, name), "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        write(f"{i}.js", f'OFFLINE.data = "{data}";\n')
    write("index.js", f"OFFLINE.names = {json.dumps(FILES)};\nOFFLINE.code = {json.dumps(CODE)};\n")
    size = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
    print(f"Packed {len(FILES)} files into frontend/offline ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
