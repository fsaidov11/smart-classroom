"""Integration test for the optional pose plug-in (rtmlib + RTMPose ONNX interface).

A stand-in ONNX model with RTMPose-m's exact input/output signature (input 1x3x256x192,
outputs simcc_x 1x17x384 and simcc_y 1x17x512) returns a fixed "right hand raised" pose.
This checks our integration with rtmlib's real pre/post-processing (box -> keypoints in frame
pixels -> hand_raised). It does NOT measure pose accuracy: the real model is downloaded by
rtmlib on the user's machine.
"""
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("rtmlib")
from onnx import TensorProto, helper  # noqa: E402

from app.vision.pose import RtmlibPose, hand_raised  # noqa: E402

# keypoints in model-input pixels (192 wide x 256 high): upright person, right arm up
KP = {0: (96, 50), 1: (90, 44), 2: (102, 44), 3: (84, 48), 4: (108, 48), 5: (70, 90), 6: (122, 90),
      7: (60, 140), 8: (140, 60), 9: (58, 185), 10: (145, 15), 11: (78, 170), 12: (114, 170),
      13: (78, 210), 14: (114, 210), 15: (78, 250), 16: (114, 250)}


def stand_in_model(path):
    sx = np.zeros((1, 17, 384), np.float32)
    sy = np.zeros((1, 17, 512), np.float32)
    for k, (x, y) in KP.items():
        sx[0, k, int(x * 2)] = 1.0  # SimCC split ratio 2
        sy[0, k, int(y * 2)] = 1.0
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 256, 192])
    outs = [helper.make_tensor_value_info("simcc_x", TensorProto.FLOAT, [1, 17, 384]),
            helper.make_tensor_value_info("simcc_y", TensorProto.FLOAT, [1, 17, 512])]
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], keepdims=0),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
        helper.make_node("Add", ["z", "cx"], ["simcc_x"]),
        helper.make_node("Add", ["z", "cy"], ["simcc_y"]),
    ]
    inits = [helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]),
             helper.make_tensor("cx", TensorProto.FLOAT, sx.shape, sx.ravel()),
             helper.make_tensor("cy", TensorProto.FLOAT, sy.shape, sy.ravel())]
    g = helper.make_graph(nodes, "rtmpose_standin", [inp], outs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_rtmlib_integration_maps_keypoints_into_the_box(tmp_path):
    path = tmp_path / "standin.onnx"
    stand_in_model(path)
    pose = RtmlibPose(model=str(path))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    box = (1000.0, 300.0, 1192.0, 556.0)  # 192x256: same aspect as the model input
    kps = pose.estimate(frame, [box])
    assert len(kps) == 1 and kps[0].shape == (17, 3)
    # nose lands inside the box at the expected place (rtmlib pads boxes by 1.25)
    nx, ny = kps[0][0, :2]
    assert 1000 < nx < 1192 and 300 < ny < 556
    assert hand_raised(kps[0]) is True
