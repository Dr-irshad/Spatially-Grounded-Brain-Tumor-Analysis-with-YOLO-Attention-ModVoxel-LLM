"""TensorRT FP16 export for the 30 FPS deployment profile (Section 3.7.3)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import EVAL_BATCH_SIZE, INPUT_SIZE, TENSORRT_PRECISION
from .yolo_attention import YOLOAttention


def export_onnx(model: torch.nn.Module, onnx_path: Path) -> None:
    model.eval()
    dummy = torch.zeros(EVAL_BATCH_SIZE, 3, INPUT_SIZE[0], INPUT_SIZE[1])
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["mask"],
        opset_version=17,
        dynamic_axes=None,
    )


class _OnnxMask(torch.nn.Module):
    def __init__(self, detector: YOLOAttention):
        super().__init__()
        self.detector = detector

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.detector(x)["mask"]


def build_fp16_engine(onnx_path: Path, engine_path: Path) -> None:
    """Compile an ONNX graph with TensorRT FP16. CUDA 12.1 is the manuscript runtime."""
    if TENSORRT_PRECISION != "fp16":
        raise RuntimeError("Section 3.7.3 locks deployment precision to FP16")
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    payload = onnx_path.read_bytes()
    if not parser.parse(payload):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT could not parse the ONNX graph: " + "; ".join(errors))
    config = builder.create_builder_config()
    if not builder.platform_has_fast_fp16:
        raise RuntimeError("This CUDA device does not expose fast FP16")
    config.set_flag(trt.BuilderFlag.FP16)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT did not return an engine")
    engine_path.write_bytes(serialized)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO-Attention to a TensorRT FP16 engine.")
    parser.add_argument("--onnx", default="weights/yolo_attention.onnx")
    parser.add_argument("--engine", default="weights/yolo_attention_fp16.engine")
    parser.add_argument("--checkpoint", default="")
    args = parser.parse_args()
    detector = YOLOAttention()
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        detector.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    onnx_path = Path(args.onnx)
    engine_path = Path(args.engine)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(_OnnxMask(detector), onnx_path)
    build_fp16_engine(onnx_path, engine_path)


if __name__ == "__main__":
    main()
