import pytest
import mobile.filterchain as mod

CASES = [
    ("pfc_layer_undo", (1,)),
    ("pfc_same_pipeline", (1,)),
    ("pfc_throttle_render", (1,)),
    ("pfc_params_persist", (1,)),
    ("pfc_export_original", (1,)),
    ("pfc_color_space", (1,)),
    ("load_filterchain", (1,)),
    ("build_filterchain", (1,)),
    ("render_filterchain", (1,)),
    ("validate_filterchain", (1,)),
    ("metrics_filterchain", (1,)),
    ("audit_filterchain", (1,)),
    ("fallback_filterchain", (1,)),
    ("determinism_filterchain", (1,)),
    ("replay_filterchain", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
