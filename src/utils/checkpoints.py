def unwrap_model(model):
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def normalize_state_dict(state):
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        return state

    def _strip_prefix(d, prefix):
        if any(k.startswith(prefix) for k in d):
            return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in d.items()}
        return d

    def _strip_nested_segment(d, segment):
        if any(segment in k for k in d):
            return {k.replace(segment, ""): v for k, v in d.items()}
        return d

    for _ in range(2):
        state = _strip_prefix(state, "module.")
        state = _strip_prefix(state, "_orig_mod.")
        state = _strip_nested_segment(state, "module.")
        state = _strip_nested_segment(state, "_orig_mod.")
    return state


def remap_state_dict_for_model(state, model):
    """
    Best-effort key remapping between wrapper and non-wrapper checkpoints.

    Supports:
    - loading plain `precision` checkpoints into `precision_semantic` (`base.*` keys),
    - loading wrapper checkpoints into plain models (strip `base.`).
    """
    if not isinstance(state, dict):
        return state
    try:
        model_keys = set(model.state_dict().keys())
    except Exception:
        return state

    state_has_base = any(k.startswith("base.") for k in state.keys())
    model_expects_base = any(k.startswith("base.") for k in model_keys)

    if model_expects_base and not state_has_base:
        mapped = {f"base.{k}": v for k, v in state.items() if f"base.{k}" in model_keys}
        if mapped:
            passthrough = {k: v for k, v in state.items() if k in model_keys}
            mapped.update(passthrough)
            return mapped

    if state_has_base and not model_expects_base:
        mapped = {
            k[len("base."):]: v
            for k, v in state.items()
            if k.startswith("base.") and k[len("base."):] in model_keys
        }
        if mapped:
            passthrough = {k: v for k, v in state.items() if k in model_keys}
            mapped.update(passthrough)
            return mapped

    return state
