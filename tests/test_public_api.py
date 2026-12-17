import subprocess
import sys


def test_public_api_exposes_lamp_pipeline():
    import lamp
    from lamp import LAMPPipeline
    from lamp.run_lamp import main

    assert LAMPPipeline.__name__ == "LAMPPipeline"
    assert callable(main)
    assert "LAMPPipeline" in lamp.__all__


def test_module_help_lists_cli_options():
    result = subprocess.run(
        [sys.executable, "-m", "lamp", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "LAMP - Long-read Transcriptome Assembly Merge Platform" in result.stdout
    assert "--gtf-files" in result.stdout


def test_post_filter_prediction_filename():
    from lamp.core.post_filtering import PostFilter

    assert PostFilter.PREDICTION_FILENAME == "lamp_prediction.tsv"


def test_bundled_model_ships_inside_the_package():
    from pathlib import Path

    import lamp
    from lamp.run_lamp import DEFAULT_MODEL

    assert DEFAULT_MODEL.is_file()
    assert Path(lamp.__file__).resolve().parent in DEFAULT_MODEL.resolve().parents


def test_lamp_train_command_is_registered():
    import tomllib
    from pathlib import Path

    from lamp import run_model_training

    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())

    assert pyproject["project"]["scripts"]["lamp-train"] == "lamp.run_model_training:main"
    assert callable(run_model_training.main)


def test_lamp_train_chooses_cutoffs_and_uses_all_cpus_by_default():
    import os

    from lamp.run_model_training import build_arg_parser

    parser = build_arg_parser()
    args = parser.parse_args(["--gtf-files", "a.gtf", "--fastq-files", "a.fq", "--genome", "g.fa", "--output-dir", "o"])

    assert parser.prog == "lamp-train"
    assert (args.met_cutoff, args.set_cutoff) == (None, None)
    assert args.threads == (os.cpu_count() or 1)
    assert "held-out chromosome" in parser.format_help()


def test_lamp_rejects_duplicate_sample_names_before_running(tmp_path):
    for sample in ("s1", "s2"):
        (tmp_path / sample).mkdir()
        (tmp_path / sample / "transcripts.gtf").write_text("")
        (tmp_path / f"{sample}.fq").write_text("")
    (tmp_path / "g.fa").write_text(">c\nA\n")
    args = ["--gtf-files", str(tmp_path / "s1/transcripts.gtf"), str(tmp_path / "s2/transcripts.gtf"),
            "--fastq-files", str(tmp_path / "s1.fq"), str(tmp_path / "s2.fq"), "--genome", str(tmp_path / "g.fa")]

    result = subprocess.run([sys.executable, "-m", "lamp", *args, "--output", str(tmp_path / "out/merged.gtf")],
                            capture_output=True, text=True, cwd=tmp_path)

    assert result.returncode == 2
    assert "--sample-ids" in result.stderr
    assert not (tmp_path / "out").exists()


def test_both_commands_accept_the_pacbio_hifi_preset():
    from lamp.run_lamp import build_arg_parser as lamp_parser
    from lamp.run_model_training import build_arg_parser as train_parser

    common = ["--gtf-files", "a.gtf", "--fastq-files", "a.fq", "--genome", "g.fa", "--minimap2-preset", "map-hifi"]

    assert lamp_parser().parse_args([*common, "--output", "o.gtf"]).minimap2_preset == "map-hifi"
    assert train_parser().parse_args([*common, "--output-dir", "o"]).minimap2_preset == "map-hifi"


def _training_inputs(tmp_path, positive_chrom):
    (tmp_path / "a.gtf").write_text('chr1\tT\texon\t1\t9\t.\t+\t.\ttranscript_id "a";\n')
    (tmp_path / "pos.gtf").write_text("".join(
        f'{positive_chrom}\tT\texon\t{start}\t{start + 8}\t.\t+\t.\ttranscript_id "{tid}";\n'
        for tid, start in (("single", 1), ("multi", 100), ("multi", 200))))
    (tmp_path / "a.fq").write_text("@r\nACGT\n+\nIIII\n")
    (tmp_path / "g.fa").write_text(">chr1\nA\n")
    return ["--gtf-files", str(tmp_path / "a.gtf"), "--fastq-files", str(tmp_path / "a.fq"),
            "--genome", str(tmp_path / "g.fa"), "--output-dir", str(tmp_path / "out"),
            "--train-model", "--positive-gtf", str(tmp_path / "pos.gtf")]


def test_lamp_train_rejects_bad_cutoffs_and_mismatched_chromosome_names_up_front(tmp_path):
    def run(args):
        return subprocess.run([sys.executable, "-m", "lamp.run_model_training", *args],
                              capture_output=True, text=True, cwd=tmp_path)

    bad_cutoff = run([*_training_inputs(tmp_path, "chr1"), "--met-cutoff", "35"])
    assert bad_cutoff.returncode == 2 and "--met-cutoff" in bad_cutoff.stderr

    mismatch = run(_training_inputs(tmp_path, "1"))
    assert mismatch.returncode == 2 and "chromosome" in mismatch.stderr
    assert not (tmp_path / "out").exists()


def test_lamp_train_rejects_a_positive_gtf_lacking_single_or_multi_exon_transcripts_up_front(tmp_path):
    args = _training_inputs(tmp_path, "chr1")
    for kept, missing in (('"multi"', "single-exon"), ('"single"', "multi-exon")):
        positives = [line for line in (tmp_path / "pos.gtf").read_text().splitlines(keepends=True) if kept in line]
        (tmp_path / f"pos_{missing}.gtf").write_text("".join(positives))
        args[-1] = str(tmp_path / f"pos_{missing}.gtf")

        result = subprocess.run([sys.executable, "-m", "lamp.run_model_training", *args],
                                capture_output=True, text=True, cwd=tmp_path)

        assert result.returncode == 2 and f"no {missing} transcripts" in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


def test_lamp_rejects_cutoff_overrides_outside_the_unit_interval(tmp_path):
    (tmp_path / "a.gtf").write_text('c\tT\texon\t1\t9\t.\t+\t.\ttranscript_id "a";\n')
    (tmp_path / "a.fq").write_text("@r\nACGT\n+\nIIII\n")
    (tmp_path / "g.fa").write_text(">c\nA\n")
    args = ["--gtf-files", str(tmp_path / "a.gtf"), "--fastq-files", str(tmp_path / "a.fq"),
            "--genome", str(tmp_path / "g.fa"), "--output", str(tmp_path / "out/m.gtf"), "--set-min-score", "1.5"]

    result = subprocess.run([sys.executable, "-m", "lamp", *args], capture_output=True, text=True, cwd=tmp_path)

    assert result.returncode == 2 and "--set-min-score" in result.stderr


def test_both_commands_report_their_version():
    import lamp

    for module, name in (("lamp", "lamp"), ("lamp.run_model_training", "lamp-train")):
        result = subprocess.run([sys.executable, "-m", module, "--version"], capture_output=True, text=True)
        assert result.returncode == 0
        assert result.stdout.strip() == f"{name} {lamp.__version__}"
