from scripts.data.normalize_p2_run_dataset import normalize


def test_normalize_records_legacy_path_and_is_idempotent():
    run = {"dataset": "P2/data/legacy"}

    normalized = normalize(run, "datasets/interim/canonical")
    normalized_again = normalize(normalized, "datasets/interim/canonical")

    assert normalized_again["dataset"] == "datasets/interim/canonical"
    assert normalized_again["dataset_original"] == "P2/data/legacy"
