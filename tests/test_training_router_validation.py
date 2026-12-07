from __future__ import annotations

import copy

import pytest

from backend.trainer import model_compatibility
from backend.trainer.config_manager import load_default_config
from backend.trainer.train_router import TrainingRouter
from backend.trainer.base_trainer import TrainerError


def _profile_without_torchvision() -> dict:
    return {
        "cpu": {"ram_total_gb": 32},
        "gpu": {
            "cuda_available": False,
            "fp16_supported": False,
            "selected_device": None,
        },
        "packages": {
            "torch": True,
            "torchvision": False,
            "ultralytics": False,
            "onnx": True,
            "onnxruntime": False,
            "tensorrt": False,
        },
        "readiness": [],
        "readiness_score": 0,
    }


def test_direct_router_start_rejects_disabled_model_before_worker(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        model_compatibility, "get_hardware_profile", _profile_without_torchvision
    )
    monkeypatch.setattr(
        "backend.trainer.train_router.validate_dataset",
        lambda _config: {
            "valid": True,
            "dataset_format": "classification_folder",
            "total_images": 4,
            "warnings": [],
            "errors": [],
            "recommended_fixes": [],
        },
    )

    config = copy.deepcopy(load_default_config())
    config["model"]["id"] = "resnet18"
    config["dataset"]["path"] = str(tmp_path)
    router = TrainingRouter()

    with pytest.raises(TrainerError, match="TorchVision is not installed"):
        router.start(config)

    assert router.get_status()["running"] is False
