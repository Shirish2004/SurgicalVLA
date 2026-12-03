from pathlib import Path

import pytest
import yaml

from surgicalvla.modules.configuration_smolvla_moe import SmolVLAMoEConfig

REF = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/smolvla_reference.yaml").read_text())
FEATURES = REF["features"]


def reference_config() -> SmolVLAMoEConfig:
    kw = {k: v for f in FEATURES.values() for k, v in f.items() if k != "tokens_per_image"}
    kw["resize_imgs_with_padding"] = tuple(kw["resize_imgs_with_padding"])
    return SmolVLAMoEConfig(**kw, **REF["backbone"])


@pytest.mark.parametrize("feature", sorted(FEATURES))
def test_reference_feature_can_be_switched_on(feature):
    cfg = reference_config()
    for k, v in FEATURES[feature].items():
        if k == "tokens_per_image":
            continue
        got = getattr(cfg, k)
        assert (list(got) if isinstance(got, tuple) else got) == v, (feature, k)


def test_layer_skipping_truncates_the_vlm():
    assert reference_config().num_vlm_layers < 32


def test_interleaving_alternates_cross_and_self_attention():
    cfg = reference_config()
    kinds = ["self" if i % cfg.self_attn_every_n_layers == 0 else "cross" for i in range(cfg.num_vlm_layers)]
    assert kinds.count("self") == kinds.count("cross")


def test_execution_horizon_never_exceeds_chunk():
    cfg = reference_config()
    assert 0 < cfg.n_action_steps <= cfg.chunk_size


def test_vlm_unfreeze_defaults_off():
    assert reference_config().vlm_unfreeze == []
