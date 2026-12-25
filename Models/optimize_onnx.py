"""
Make small, browser-friendly copies of the two models. No retraining.

Reads   Models/ddpm_face.onnx and Models/ddpm_mnist.onnx   (left untouched)
Writes  Models/ddpm_face_int8.onnx    (about a quarter of the size)
        Models/ddpm_mnist_fp16.onnx   (half the size)

What it does
  1. Fixes the batch size to 1, so every shape in the graph becomes a constant.
  2. Stores the face weights as 8-bit integers with one scale per output
     channel. The much smaller digit model loses accuracy that way (about 4%
     against 0.2%), so its weights are stored as 16-bit floats instead.
     Either way the weights are turned back into float32 once, when the browser
     loads the model, so the maths of every denoising step stays float32 and
     runs on both WebGPU and WebAssembly.

Usage (from the project root):
    pip install onnx onnxruntime numpy
    python Models/optimize_onnx.py
"""

import os
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("ddpm_face", "int8"), ("ddpm_mnist", "fp16")]

MIN_SIZE = 4096   # smaller tensors (biases, norms) stay float32


def simplify(src, dst):
    """Fix the batch size and let ONNX Runtime fold the constant shape maths."""
    model = onnx.load(src)
    make_dim_param_fixed(model.graph, "batch", 1)
    fixed = dst + ".fixed.onnx"
    onnx.save(model, fixed)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = dst
    ort.InferenceSession(fixed, opts, providers=["CPUExecutionProvider"])


def channel_axis(node, input_index):
    """The axis of a weight that gets its own scale."""
    if node.op_type == "ConvTranspose":
        return 1
    if node.op_type in ("Conv", "Gather"):
        return 0
    if node.op_type == "Gemm":
        trans_b = any(a.name == "transB" and a.i for a in node.attribute)
        return 0 if trans_b else 1
    return -1   # MatMul: last axis


def shrink(model, kind):
    graph = model.graph
    users = {}
    for node in graph.node:
        for i, name in enumerate(node.input):
            users.setdefault(name, (node, i))

    new_nodes, kept, count = [], [], 0
    for init in graph.initializer:
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.size < MIN_SIZE or w.ndim < 2 or init.name not in users:
            kept.append(init)
            continue

        if kind == "fp16":
            kept.append(numpy_helper.from_array(w.astype(np.float16), init.name + "_h"))
            new_nodes.append(helper.make_node("Cast", [init.name + "_h"], [init.name],
                                              to=onnx.TensorProto.FLOAT))
            count += 1
            continue

        axis  = channel_axis(*users[init.name]) % w.ndim
        rest  = tuple(a for a in range(w.ndim) if a != axis)
        scale = np.maximum(np.abs(w).max(axis=rest, keepdims=True) / 127.0, 1e-12).astype(np.float32)
        q     = np.clip(np.round(w / scale), -127, 127).astype(np.int8)

        kept.append(numpy_helper.from_array(q, init.name + "_q"))
        kept.append(numpy_helper.from_array(scale, init.name + "_scale"))
        new_nodes.append(helper.make_node("Cast", [init.name + "_q"], [init.name + "_f"],
                                          to=onnx.TensorProto.FLOAT))
        new_nodes.append(helper.make_node("Mul", [init.name + "_f", init.name + "_scale"], [init.name]))
        count += 1

    del graph.initializer[:]
    graph.initializer.extend(kept)
    old_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes + old_nodes)
    return count


def check(a_path, b_path):
    """Compare the noise prediction of both files on the same input."""
    a = ort.InferenceSession(a_path, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(b_path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    for t in (999, 500, 50):
        shape = [1] + a.get_inputs()[0].shape[1:]
        feeds = {"x": rng.standard_normal(shape).astype(np.float32), "t": np.array([t])}
        if len(a.get_inputs()) == 3:
            feeds["label"] = np.array([3])
        ya, yb = a.run(None, feeds)[0], b.run(None, feeds)[0]
        err = np.sqrt(np.mean((ya - yb) ** 2)) / np.sqrt(np.mean(ya ** 2))
        print(f"  t={t:4d}  relative error {err * 100:.2f}%")


def convert(name, kind):
    src = os.path.join(HERE, name + ".onnx")
    dst = os.path.join(HERE, f"{name}_{kind}.onnx")
    with tempfile.TemporaryDirectory() as tmp:
        simple = os.path.join(tmp, "simple.onnx")
        simplify(src, simple)
        model = onnx.load(simple)
        count = shrink(model, kind)
        onnx.checker.check_model(model)
        onnx.save(model, dst)
    print(f"{name}: {count} weight tensors, "
          f"{os.path.getsize(src) / 1e6:.1f} MB -> {os.path.getsize(dst) / 1e6:.1f} MB")
    check(src, dst)


if __name__ == "__main__":
    for model_name, storage in MODELS:
        convert(model_name, storage)
