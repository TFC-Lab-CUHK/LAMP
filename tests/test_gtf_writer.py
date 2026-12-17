"""Tests for 3' end refinement when writing the final GTF."""

import pytest

from lamp.common.types import ExonInfo, MergedTranscriptInfo
from lamp.feature_extraction.extraction import extract_boundary_junctions
from lamp.parsers.gtf_writer import MIN_TERMINAL_EXON_LENGTH, GTFWriter

ORIGINAL_TERMINAL_EXON = 400


def _tx(strand):
    exons = [(100, 499), (600, 799), (900, 1299)]  # 400, 200 and 400 bp: the 3' exon is 400 bp on either strand
    return MergedTranscriptInfo(
        transcript_id="t", chromosome="c1", strand=strand, start=exons[0][0], end=exons[-1][1],
        exons=[ExonInfo(s, e) for s, e in exons], source_samples={"s1"},
    )


def _terminal_exon_length(tx):
    exon = tx.exons[-1] if tx.strand == "+" else tx.exons[0]
    return exon.end - exon.start + 1


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("kept, expected", [
    (100, 100),
    (MIN_TERMINAL_EXON_LENGTH, MIN_TERMINAL_EXON_LENGTH),
    (MIN_TERMINAL_EXON_LENGTH - 1, ORIGINAL_TERMINAL_EXON),  # would leave a stub: keep the assembled end
    (1, ORIGINAL_TERMINAL_EXON),                            # read ends piled up on the last junction
])
def test_refined_end_trims_the_terminal_exon_but_never_to_a_stub(tmp_path, strand, kept, expected):
    tx = _tx(strand)
    junction = extract_boundary_junctions({"t": tx})["t"]
    dominant_termination = junction.right_transcript_pos + kept - 1  # transcript position of the new last base

    updated = GTFWriter(tmp_path / "out.gtf").update_transcript_boundaries(dominant_termination, tx, junction)

    assert _terminal_exon_length(updated) == expected
    assert (updated.start, updated.end) == (updated.exons[0].start, updated.exons[-1].end)
