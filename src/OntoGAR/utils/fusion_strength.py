"""Checkpoint identity and explicit shared-to-namespace stage initialization.

No model imports are needed. Tensor operations use the checkpoint tensors,
so read-only launch/config tools remain independent of PyTorch.
"""
from collections import OrderedDict

NAMESPACE_ORDER = ("MF", "BP", "CC")
SCALE_KEY = "model.pcrr_head.logit_scale"


def fusion_strength_protocol(head):
    return dict(version=1, mode=head.fusion_scale_mode,
                namespace_order=list(NAMESPACE_ORDER))


def checkpoint_scale_mode(checkpoint):
    state = checkpoint.get("state_dict", checkpoint)
    tensor = state.get(SCALE_KEY)
    saved = checkpoint.get("ontogar_fusion_strength")
    if tensor is None:
        if saved is not None:
            raise ValueError("Fusion-strength metadata exists without its parameter")
        return None
    shape = tuple(tensor.shape)
    if shape not in ((), (3,)):
        raise ValueError(f"Unexpected fusion-strength shape: {shape}")
    inferred = "shared" if shape == () else "namespace"
    if saved is None:
        if inferred == "namespace":
            raise ValueError("Namespace checkpoint lacks recorded MF/BP/CC order")
        return inferred  # Original scalar checkpoints predate this metadata.
    if (saved.get("version") != 1 or saved.get("mode") != inferred
            or saved.get("namespace_order") != list(NAMESPACE_ORDER)):
        raise ValueError("Fusion-strength checkpoint metadata/shape/order mismatch")
    return inferred


def validate_fusion_strength_checkpoint(head, checkpoint):
    saved = checkpoint_scale_mode(checkpoint)
    if saved is not None and saved != head.fusion_scale_mode:
        raise ValueError(
            f"Checkpoint fusion_scale_mode={saved}, configured={head.fusion_scale_mode}. "
            "For inference/resume use the saved mode. To change shared to namespace "
            "for a new Stage 3 run, use initialization.checkpoint_path, not resume."
        )


def stage_initialization_fusion_state(head, checkpoint):
    """Copy a scalar into three equal entries without changing other weights.

    This is weights-only initialization, never an optimizer-state conversion.
    Namespace-to-shared conversion is deliberately undefined.
    """
    saved = checkpoint_scale_mode(checkpoint)
    state = checkpoint.get("state_dict", checkpoint)
    if saved is None or saved == head.fusion_scale_mode:
        return state, None
    if saved != "shared" or head.fusion_scale_mode != "namespace":
        raise ValueError("Namespace-to-shared stage initialization is not supported")
    source = state[SCALE_KEY]
    copied = OrderedDict(state)
    if hasattr(state, "_metadata"):
        copied._metadata = state._metadata
    copied[SCALE_KEY] = source.detach().reshape(1).repeat(3).clone()
    if not bool(copied[SCALE_KEY].isfinite().all()):
        raise ValueError("Cannot initialize fusion from a non-finite strength")
    return copied, dict(
        version=1, conversion="shared_to_namespace_equal_copy",
        namespace_order=list(NAMESPACE_ORDER),
        source_value=float(source.detach().cpu()),
    )
