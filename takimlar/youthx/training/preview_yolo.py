"""Resize the static grid of YouthX's 576px YOLO11s ONNX export, keeping learned weights."""
import sys
import numpy as np
import onnx
from onnx import numpy_helper


def resize(source, target, size):
    model = onnx.load(source)
    graph = model.graph
    dims = graph.input[0].type.tensor_type.shape.dim
    assert [d.dim_value for d in dims] == [1,3,576,576] and size % 32 == 0 and size > 0
    dims[2].dim_value = dims[3].dim_value = size
    hw = size // 32
    grids, strides = [], []
    for stride in (8,16,32):
        n = size//stride
        y,x = np.mgrid[:n,:n]
        grids.append(np.stack([x,y]).reshape(1,2,-1)+.5)
        strides.append(np.full((1,n*n),stride))
    grid = np.concatenate(grids,axis=-1)
    count = grid.shape[-1]
    graph.output[0].type.tensor_type.shape.dim[-1].dim_value = count
    del graph.value_info[:]
    replacements = {
        "/model.10/m/m.0/attn/Constant": [1,4,128,hw*hw],
        "/model.10/m/m.0/attn/Constant_2": [1,256,hw,hw],
        "/model.10/m/m.0/attn/Constant_3": [1,256,hw,hw],
        "/model.23/dfl/Constant": [1,4,16,count],
        "/model.23/dfl/Constant_1": [1,4,count],
        "/model.23/Constant_12": grid, "/model.23/Constant_13": grid,
        "/model.23/Constant_15": np.concatenate(strides,axis=-1),
    }
    for node in graph.node:
        if node.name in replacements:
            tensor = node.attribute[0].t
            array = np.asarray(replacements.pop(node.name),dtype=numpy_helper.to_array(tensor).dtype)
            tensor.CopyFrom(numpy_helper.from_array(array))
    if replacements:
        raise ValueError("Unexpected ONNX graph")
    for item in model.metadata_props:
        if item.key=="imgsz":
            item.value = str([size,size])
    onnx.checker.check_model(model,full_check=True)
    onnx.save(model,target)


if __name__ == "__main__":
    resize(sys.argv[1],sys.argv[2],int(sys.argv[3]))
