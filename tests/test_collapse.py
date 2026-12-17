from lamp.common.types import ExonInfo, TranscriptInfo
from lamp.parsers.collapse import TranscriptMerger


def _single_exon(tid, sample, start, end):
    return TranscriptInfo(transcript_id=tid, sample_id=sample, chromosome="chr1", strand="+",
                          start=start, end=end, exons=[ExonInfo(start, end)])


def test_single_exon_clusters_hold_each_transcript_once():
    collection = {
        "s1": {"a": _single_exon("a", "s1", 100, 600), "c": _single_exon("c", "s1", 5000, 5600)},
        "s2": {"b": _single_exon("b", "s2", 150, 650)},
    }
    merger = TranscriptMerger()

    single, multi = merger.process_transcript_collection(collection)

    assert multi == {}
    assert sorted((t.start, t.end, tuple(sorted(t.source_samples))) for t in single.values()) == [
        (100, 650, ("s1", "s2")), (5000, 5600, ("s1",))]
    assert merger.merge_stats["single_exon_no_merge"] == 1
    assert merger.merge_stats["single_exon_overlap_merge"] == 2
    assert merger.merge_stats["single_exon_clusters"] == 1


def test_single_exon_transcripts_sharing_an_id_across_samples_are_all_kept():
    # StringTie without -l names transcripts STRG.<gene>.<n> in every sample, so IDs repeat across samples
    collection = {
        "s1": {"STRG.1.1": _single_exon("STRG.1.1", "s1", 100, 600),
               "STRG.2.1": _single_exon("STRG.2.1", "s1", 9000, 9600)},
        "s2": {"STRG.1.1": _single_exon("STRG.1.1", "s2", 120, 620),
               "STRG.2.1": _single_exon("STRG.2.1", "s2", 20000, 20500)},
    }

    single, _ = TranscriptMerger().process_transcript_collection(collection)

    assert sorted((t.start, t.end, tuple(sorted(t.source_samples))) for t in single.values()) == [
        (100, 620, ("s1", "s2")), (9000, 9600, ("s1",)), (20000, 20500, ("s2",))]
