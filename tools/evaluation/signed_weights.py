"""Rewrite uint8 weights of a dynamic-int8 ONNX file as int8. The numbers they stand for do not change.

    python tools/evaluation/signed_weights.py kidney_from_kaggle.onnx kidney_model_int8.onnx

Why: on Intel CPUs with AMX, onnxruntime (1.22 to 1.24 checked) returns wrong sums for uint8 weights when the
feature map is 7x7, and the v5 kidney model then gives nonsense. Weight and zero point both move by 128, so
(weight - zero_point) is the same and every other CPU gives the same answer as before.
The fracture model keeps uint8: at 384 px its maps do not trigger the bug, and uint8 is much faster there.
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

source, target = sys.argv[1:]
model = onnx.load(source)
tensors = {t.name: t for t in model.graph.initializer}
for node in model.graph.node:
    if node.op_type in ("ConvInteger", "MatMulInteger"):
        for name in (node.input[1], node.input[3]):
            values = numpy_helper.to_array(tensors[name])
            assert values.dtype == np.uint8, f"{name} is {values.dtype}"
            tensors[name].CopyFrom(numpy_helper.from_array((values.astype(np.int16) - 128).astype(np.int8), name))
onnx.save(model, target)
