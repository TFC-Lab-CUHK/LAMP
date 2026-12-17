"""Tests for reading assembly GTFs: skipped transcripts are reported, unusual but valid input is read correctly."""

import logging

import pytest

from lamp.parsers.input_parser import InputParser


def _line(tid, start, end, chrom="c1", strand="+", feature="exon"):
    return f'{chrom}\tT\t{feature}\t{start}\t{end}\t.\t{strand}\t.\tgene_id "g"; transcript_id "{tid}";\n'


def _parse(tmp_path, *texts):
    paths = []
    for i, text in enumerate(texts):
        path = tmp_path / f"s{i + 1}.gtf"
        path.write_text(text)
        paths.append(str(path))
    return InputParser().parse_multiple_gtf_files(paths)


def test_skipped_transcripts_are_reported_per_sample(tmp_path, caplog):
    gtf = "".join([
        _line("good", 100, 200), _line("good", 300, 400),
        _line("unstranded", 1000, 2000, strand="."),
        _line("repeated", 5000, 5100), _line("repeated", 5000, 5100), _line("repeated", 5300, 5400),
        _line("overlapping", 7000, 7200), _line("overlapping", 7100, 7300),
        _line("split", 9000, 9100), _line("split", 9300, 9400, chrom="c2"),
    ])
    with caplog.at_level(logging.INFO):
        transcripts = _parse(tmp_path, gtf)["s1"]

    assert sorted(transcripts) == ["good", "repeated"]
    assert [(e.start, e.end) for e in transcripts["repeated"].exons] == [(5000, 5100), (5300, 5400)]
    assert "s1: skipped 1 transcripts without a strand" in caplog.text
    warning = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "1 with overlapping exons" in warning and "1 on several chromosomes or strands" in warning


def test_transcript_ids_may_contain_semicolons(tmp_path):
    gtf = "".join(line.replace('"a1"', '"a;1"').replace('"a2"', '"a;2"')
                  for line in (_line("a1", 100, 200), _line("a1", 300, 400), _line("a2", 100, 200),
                               _line("a2", 500, 600)))

    assert sorted(_parse(tmp_path, gtf)["s1"]) == ["a;1", "a;2"]


def test_a_sample_without_transcripts_is_named(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        collection = _parse(tmp_path, _line("t", 100, 200) + _line("t", 300, 400), "")

    assert collection["s2"] == {}
    assert "s2: no transcripts" in caplog.text


def test_no_transcripts_at_all_is_an_error_that_recognises_gff3(tmp_path):
    gff3 = ("##gff-version 3\n"
            "c1\tT\tmRNA\t100\t400\t.\t+\t.\tID=t1;Parent=g1\n"
            "c1\tT\texon\t100\t200\t.\t+\t.\tParent=t1\n"
            "c1\tT\texon\t300\t400\t.\t+\t.\tParent=t1\n")

    with pytest.raises(ValueError, match="GFF3"):
        _parse(tmp_path, gff3)
