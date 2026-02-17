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
