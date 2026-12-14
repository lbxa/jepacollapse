def load_checkpoint(path, *, expected_run_id=None):
    """Load and validate a tracked checkpoint on CPU, using tensor-only deserialization."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        raise ValueError(f"Expected a tracked JEPA checkpoint with schema version 1: {path}")
    run_id = state.get("run_id")
    counters = [state.get(key) for key in ("epoch", "updates")]
    if not isinstance(run_id, str) or not run_id or any(type(value) is not int or value < 1 for value in counters):
        raise ValueError(f"Checkpoint has invalid run ID, epoch or optimizer step: {path}")
    if expected_run_id is not None and run_id != expected_run_id:
        raise ValueError(f"Checkpoint declares run {run_id} but the selected run is {expected_run_id}: {path}")
    config, models = state.get("config"), state.get("models")
    if not isinstance(config, dict) or not isinstance(models, list) or not models:
        raise ValueError(f"Checkpoint has no tracked configuration or model state: {path}")
    return state
