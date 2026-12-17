"""Bundled models per sequencing platform and the --platform option."""

import pytest

from lamp.common.model_io import PLATFORM_MODELS, load_model_bundle
from lamp.training.train_v2 import v2_feature_names

PLATFORMS = ("ont-drna", "ont-cdna", "pacbio")


@pytest.mark.parametrize("platform", PLATFORMS)
def test_every_platform_ships_a_model_with_the_current_features(platform):
    bundle = load_model_bundle(PLATFORM_MODELS[platform])

    assert bundle["met_model"].feature_names_primary == v2_feature_names("met")
    assert bundle["set_model"].feature_names_primary == v2_feature_names("set")
    for key in ("met_model", "set_model"):
        assert 0 < bundle[key].cutoff < 1


def test_platform_sets_model_and_preset_unless_given():
    from lamp.run_lamp import platform_settings

    assert platform_settings("ont-drna") == (str(PLATFORM_MODELS["ont-drna"]), "map-ont")
    assert platform_settings("ont-cdna") == (str(PLATFORM_MODELS["ont-cdna"]), "map-ont")
    assert platform_settings("pacbio") == (str(PLATFORM_MODELS["pacbio"]), "map-hifi")
    assert platform_settings("pacbio", preset="map-pb") == (str(PLATFORM_MODELS["pacbio"]), "map-pb")
    assert platform_settings("pacbio", model="own.zip") == ("own.zip", "map-hifi")


@pytest.mark.parametrize("module", ["lamp.run_lamp", "lamp.run_model_training"])
def test_both_commands_default_to_nanopore_direct_rna(module):
    import importlib

    parser = importlib.import_module(module).build_arg_parser()
    required = ["--gtf-files", "a", "--fastq-files", "b", "--genome", "g"]
    required += ["--output", "o"] if module == "lamp.run_lamp" else ["--output-dir", "o"]
    args = parser.parse_args(required)

    assert args.minimap2_preset is None
    assert args.platform == (None if module == "lamp.run_lamp" else "ont-drna")  # lamp: else the model's, else ont-drna
    assert parser.parse_args([*required, "--platform", "pacbio"]).platform == "pacbio"


def test_a_model_trained_for_a_platform_brings_its_platform(tmp_path):
    from lamp.common.model_io import save_model_bundle
    from lamp.run_lamp import resolve_platform

    bundle = load_model_bundle(PLATFORM_MODELS["ont-drna"])
    bundle["met_model"].training_metadata["platform"] = "pacbio"
    save_model_bundle(bundle, tmp_path / "pacbio_trained.zip")

    platform, note = resolve_platform(None, tmp_path / "pacbio_trained.zip")
    assert platform == "pacbio" and "from the model" in note
    platform, note = resolve_platform("ont-drna", tmp_path / "pacbio_trained.zip")
    assert platform == "ont-drna" and "pacbio" in note
    assert resolve_platform(None, None) == ("ont-drna", None)
    assert resolve_platform(None, PLATFORM_MODELS["ont-cdna"])[0] == "ont-cdna"  # a bundled model given with --model


def test_lamp_train_records_the_platform_in_the_model(monkeypatch, tmp_path):
    from lamp import run_model_training

    captured = {}
    monkeypatch.setattr(run_model_training, "train_v2_bundle", lambda **kwargs: captured.update(kwargs) or {})
    pipeline = run_model_training.ModelTrainingPipeline.__new__(run_model_training.ModelTrainingPipeline)
    pipeline.__dict__.update(met_features={}, set_features={}, renamed_multi_exon={}, renamed_single_exon={},
                             positive_gtf="p.gtf", genome_fasta="g.fa", gtf_files=["a"], output_model=tmp_path / "m.zip",
                             met_cutoff=None, set_cutoff=None, n_bags=1, exclude_chromosomes=[], overlap_threshold=0.5,
                             threads=1, platform="pacbio")
    pipeline.run_model_training()

    assert captured["extra_metadata"] == {"platform": "pacbio"}
