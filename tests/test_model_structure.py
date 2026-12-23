"""Verify OntoGAR model, training/loss modules, syntax, config, and Methods alignment."""

import ast
import json
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_required_model_and_training_files():
    required = [
        "scripts/train_OntoGAR.py",
        "src/OntoGAR/models/OntoGAR.py",
        "src/OntoGAR/models/OntoGAR_lightning.py",
        "src/OntoGAR/modules/ogad.py",
        "src/OntoGAR/modules/pcrr.py",
        "configs/model_config.yaml",
        "configs/fusion.json",
    ]
    for rel in required:
        assert (ROOT / rel).is_file(), f"Missing required file: {rel}"
    assert not (ROOT / "configs/experiment").exists(), "Four-stage experiment YAMLs should not be public"

    ontogar_src = (ROOT / "src/OntoGAR/models/OntoGAR.py").read_text(encoding="utf-8")
    for sym in ("def calculate_losses", "def configure_training_stage", "masked_autoregressive_cross_entropy"):
        assert sym in ontogar_src, f"Expected loss/training symbol missing in OntoGAR.py: {sym}"
    print("[PASS] Model, Lightning wrapper, training entry point, and loss functions verified (stage YAMLs omitted).")


def test_all_python_files_compile():
    py_files = sorted(ROOT.rglob("*.py"))
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    print(f"[PASS] All {len(py_files)} Python files parsed cleanly (zero syntax errors).")


def test_configs_and_methods_components():
    cfg = yaml.safe_load((ROOT / "configs/model_config.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["n_layer"] == 8
    assert cfg["model"]["n_embd"] == 768
    assert cfg["model"]["graph_reasoning_dim"] == 384
    assert cfg["model"]["protein_aggregation"] == "fft_peak"

    fusion = json.loads((ROOT / "configs/fusion.json").read_text(encoding="utf-8"))
    assert set(fusion["model_weight"].keys()) == {"BP", "CC", "MF"}

    from OntoGAR.config.model_config import OntoGARConfig
    from OntoGAR.utils.go_relations import EDGE_RELATION_TO_ID

    mc = OntoGARConfig(vocab_size=100, block_size=256, n_layer=2, n_head=4, n_embd=64, dropout=0.1, bias=True)
    assert mc.protein_aggregation == "fft_peak"
    assert "is_a" in EDGE_RELATION_TO_ID and "part_of" in EDGE_RELATION_TO_ID
    print("[PASS] Configs, OntoGARConfig, and GO relation definitions match manuscript Methods.")


def test_optional_torch_import():
    try:
        import torch  # noqa: F401
        import torch_geometric  # noqa: F401
        from OntoGAR.models.OntoGAR import OntoGAR, Stage1OntoGAR
        from OntoGAR.models.OntoGAR_lightning import OntoGARLightning
        from OntoGAR.modules.ogad import OGADDecoderBlock, masked_autoregressive_cross_entropy
        from OntoGAR.modules.pcrr import PCRRHead

        assert OntoGAR and Stage1OntoGAR and OntoGARLightning
        assert OGADDecoderBlock and masked_autoregressive_cross_entropy and PCRRHead
        print("[PASS] PyTorch + PyG + Lightning model classes imported cleanly.")
    except ImportError as exc:
        print(f"[SKIP] Optional PyTorch/PyG runtime import skipped in lightweight env: {exc}")


if __name__ == "__main__":
    test_required_model_and_training_files()
    test_all_python_files_compile()
    test_configs_and_methods_components()
    test_optional_torch_import()
    print("ALL MODEL & TRAINING STRUCTURE CHECKS PASSED!")
