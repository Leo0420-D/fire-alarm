"""Model export and optimization utilities."""
import torch
from pathlib import Path

from config.settings import CHECKPOINT_DIR, DEVICE
from utils.logging_config import logger


def export_to_onnx(model: torch.nn.Module, input_size: tuple, output_path: str = None):
    """Export a PyTorch model to ONNX format for faster CPU inference."""
    if output_path is None:
        output_path = str(CHECKPOINT_DIR / "classifier.onnx")

    model.eval()
    model.to("cpu")
    dummy_input = torch.randn(1, 3, *input_size)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    logger.info(f"ONNX model exported to {output_path}")
    return output_path


def get_model_size(model: torch.nn.Module) -> dict:
    """Return parameter count and estimated file size."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    estimated_size_mb = (total_params * 4) / (1024 * 1024)
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "estimated_size_mb": estimated_size_mb,
    }


def count_parameters(model: torch.nn.Module):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
