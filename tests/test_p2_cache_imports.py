from p2.cache import build_cache
from p2.features import FeatureConfig, RunningStats, compute_features
from scripts.data.build_feature_cache import build_cache as cli_build_cache
from scripts.data.build_feature_cache import compute_features as cli_compute_features


def test_cache_public_imports_are_available():
    assert build_cache is cli_build_cache
    assert compute_features is cli_compute_features
    assert FeatureConfig().input_length > 0
    assert RunningStats is not None
