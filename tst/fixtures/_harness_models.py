# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tiny ONNX identity models for pipeline tests (built with ``onnx`` in ``--export-python``).

``MODEL_SCRIPT path_f32 path_u8``: two two-node graphs (chunk 3's pipeline tests) that return
the chip's first band as float32 ``[H, W]``, one taking float32 ``[H, W, C]`` chips and one
uint8. Every output pixel names the input pixel it came from, so placement, halo cropping,
band order, dtype and nodata handling are exact to check.
"""

MODEL_SCRIPT = r"""
import sys
import onnx
from onnx import TensorProto, helper

def build(path, elem):
    nodes, name = [], "x"
    if elem != TensorProto.FLOAT:
        nodes.append(helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT))
        name = "xf"
    nodes += [helper.make_node("Slice", [name, "starts", "ends", "axes"], ["s"]),
              helper.make_node("Squeeze", ["s", "axes"], ["y"])]
    init = [helper.make_tensor(n, TensorProto.INT64, [1], [v]) for n, v in (("starts", 0), ("ends", 1), ("axes", 2))]
    graph = helper.make_graph(nodes, "first_band", [helper.make_tensor_value_info("x", elem, ["h", "w", "c"])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["h", "w"])], initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)

build(sys.argv[1], TensorProto.FLOAT)
build(sys.argv[2], TensorProto.UINT8)
"""
