"""
Candidate-pool features for transcript confidence assessment (model v2).

Read-alignment features describe how well reads fit one candidate in isolation. The features here
describe the candidate relative to the genome and to the rest of the merged candidate pool, which
is where most surviving artifacts are visible (wrong-strand chains, alignment-shifted junctions,
truncation fragments, minor recombinants).

All counts are divided by the number of input samples so that a model trained on one cohort size
transfers to another.

Feature groups
    norm_*    sample-count-normalised read support
    ctx_*     strand-specific overlap-cluster context (read share, ratio to the dominant candidate)
    motif_*   splice-site dinucleotides on the candidate strand and on the opposite strand
    struct_*  intron/exon length extremes
    junc_*    per-intron support pooled over every candidate using that intron
    fam_*     fragment-family relations (chain is a contiguous sub-chain of a longer candidate)
    mono_*    single-exon overlap with multi-exon candidates (terminal exon / intronic / antisense)
"""

import logging
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Tuple

import numpy as np
import pandas as pd
import pysam
from interlap import InterLap

logger = logging.getLogger(__name__)

CANONICAL_PLUS = frozenset({"GTAG", "GCAG", "ATAC"})
CANONICAL_MINUS = frozenset({"CTAC", "CTGC", "GTAT"})
NEAR_JUNCTION_BP = 10
NONE_SENTINEL = -1.0

NORM_FEATURES = ("norm_src_frac", "norm_reads_per_sample", "norm_unique_per_sample", "norm_frac_samples_reads")
CTX_FEATURES = ("ctx_cluster_share", "ctx_ratio_to_max", "ctx_cluster_size_log")
MET_ONLY_FEATURES = (
    "motif_frac_canonical", "motif_n_noncanonical", "motif_frac_canonical_flipped", "motif_frac_gtag",
    "struct_n_introns", "struct_min_intron", "struct_max_intron_log", "struct_min_internal_exon",
    "struct_first_exon", "struct_last_exon",
    "junc_min_sample_frac", "junc_mean_sample_frac", "junc_min_reads_norm", "junc_min_share",
    "junc_mean_share", "junc_max_stronger_near", "junc_n_stronger_near",
    "fam_n_parents", "fam_child_parent_ratio", "fam_family_share", "fam_missing_5p", "fam_missing_3p",
    "fam_tss_extension", "fam_tes_extension",
)
SET_ONLY_FEATURES = ("mono_exonic_frac", "mono_intronic_frac", "mono_antisense_frac", "mono_terminal_frac",
                     "mono_reads_vs_multi")
MET_POOL_FEATURES = MET_ONLY_FEATURES + NORM_FEATURES + CTX_FEATURES
SET_POOL_FEATURES = SET_ONLY_FEATURES + NORM_FEATURES + CTX_FEATURES

READ_COLUMNS = ("total_reads", "unique_reads", "num_samples_with_reads")
NON_FEATURE_FIELDS = frozenset({"transcript_id", "samples_with_support"})


# ============================================================================
# Frame construction
# ============================================================================

def _read_value(record: Any, name: str) -> float:
    if record is None:
        return 0.0
    if isinstance(record, Mapping):
        return float(record.get(name, 0) or 0)
    return float(getattr(record, name, 0) or 0)


def candidate_frame(transcripts: Mapping[str, Any], read_features: Mapping[str, Any], multi_exon: bool) -> pd.DataFrame:
    """Build the per-candidate frame used by the feature functions (unscored candidates have 0 reads)."""
    rows = []
    for tid, tx in transcripts.items():
        exons = tuple(sorted((e.start, e.end) for e in tx.exons))
        introns = tuple((exons[i][1], exons[i + 1][0]) for i in range(len(exons) - 1))
        record = read_features.get(tid)
        rows.append({
            "transcript_id": tid, "chrom": tx.chromosome, "strand": tx.strand,
            "start": tx.start, "end": tx.end, "exons": exons,
            "chain": (tx.chromosome, tx.strand, introns) if multi_exon else None,
            "sources": frozenset(tx.source_samples), "n_source_samples": len(tx.source_samples),
            **{name: _read_value(record, name) for name in READ_COLUMNS},
        })
    columns = ["transcript_id", "chrom", "strand", "start", "end", "exons", "chain", "sources",
               "n_source_samples", *READ_COLUMNS]
    return pd.DataFrame(rows, columns=columns).set_index("transcript_id")


def _reads(frame: pd.DataFrame) -> pd.Series:
    return frame.total_reads.fillna(0.0)


def assign_clusters(met: pd.DataFrame, set_: pd.DataFrame) -> pd.Series:
    """Sweep-merge overlapping candidate spans per (chrom, strand) into cluster ids (both classes)."""
    spans = pd.concat([met[["chrom", "strand", "start", "end"]], set_[["chrom", "strand", "start", "end"]]])
    spans = spans.sort_values(["chrom", "strand", "start"])
    cluster_ids, current, last_key, last_end = [], -1, None, -1
    for chrom, strand, start, end in spans.itertuples(index=False):
        key = (chrom, strand)
        if key != last_key or start > last_end:
            current += 1
            last_key, last_end = key, end
        else:
            last_end = max(last_end, end)
        cluster_ids.append(current)
    return pd.Series(cluster_ids, index=spans.index, name="cluster", dtype=int)


# ============================================================================
# Multi-exon features
# ============================================================================

def _index_matches(genome: Path, index: Path) -> bool:
    """Whether a ``.fai`` index fits the FASTA: each sequence starts right after its own header line, and the last
    one ends at the end of the file (file dates are not reliable, e.g. after ``cp -p``)."""
    try:
        entries = [line.split("\t") for line in index.read_text().splitlines() if line.strip()]
        size = genome.stat().st_size
        with open(genome, "rb") as handle:
            for name, length, offset, line_bases, line_width, *_ in entries:
                offset = int(offset)
                window = max(0, offset - 4096)
                handle.seek(window)
                before = handle.read(offset - window)
                header = before.rstrip(b"\r\n").rsplit(b"\n", 1)[-1]
                if not before.endswith(b"\n") or header[1:].split()[:1] != [name.encode()] or header[:1] != b">":
                    return False
        name, length, offset, line_bases, line_width, *_ = entries[-1]
        length, offset, line_bases, line_width = int(length), int(offset), int(line_bases), int(line_width)
        full_lines, rest = divmod(length, line_bases)
        end = offset + full_lines * line_width + (rest + line_width - line_bases if rest else 0)
        return end - (line_width - line_bases) <= size <= end + 2
    except (OSError, ValueError, IndexError, ZeroDivisionError):
        return False


def _index_in(directory: str, genome: Path) -> Tuple[Path, str]:
    """Index ``genome`` into ``directory``; a FASTA with uneven line lengths is first rewritten there."""
    index = str(Path(directory) / "genome.fa.fai")
    try:
        pysam.faidx(str(genome), "--fai-idx", index)
        return genome, index
    except pysam.utils.SamtoolsError:
        from Bio import SeqIO
        logger.info("The genome FASTA has uneven line lengths; indexing a rewrapped copy")
        rewrapped = Path(directory) / "genome.fa"
        with open(genome) as source, open(rewrapped, "w") as target:
            SeqIO.write(SeqIO.parse(source, "fasta"), target, "fasta")
        pysam.faidx(str(rewrapped), "--fai-idx", index)
        return rewrapped, index


@contextmanager
def _open_genome(genome_fasta: str) -> Iterator[pysam.FastaFile]:
    """Open the genome FASTA, using its ``.fai`` only if the index fits the file.

    Otherwise the index is built in a temporary directory, so nothing is written next to the genome (whose directory
    may be read-only) and a stale index cannot return wrong sequence.
    """
    genome = Path(genome_fasta)
    index = Path(f"{genome}.fai")
    if index.is_file() and _index_matches(genome, index):
        with pysam.FastaFile(str(genome)) as fasta:
            yield fasta
        return
    with tempfile.TemporaryDirectory() as tmp:
        fasta_path, tmp_index = _index_in(tmp, genome)
        with pysam.FastaFile(str(fasta_path), filepath_index=tmp_index) as fasta:
            yield fasta


def _motifs(introns, fasta: pysam.FastaFile) -> Dict:
    out = {}
    refs = set(fasta.references)
    for chrom, left, right in introns:
        if chrom not in refs:
            out[(chrom, left, right)] = "NNNN"
            continue
        donor = fasta.fetch(chrom, left, left + 2)          # first two intron bases
        acceptor = fasta.fetch(chrom, right - 3, right - 1)  # last two intron bases
        out[(chrom, left, right)] = (donor + acceptor).upper()
    return out


def _intron_support(met: pd.DataFrame) -> Tuple[Dict, Dict]:
    """Pool read and sample support over every candidate carrying each (chrom, strand, intron)."""
    reads, samples = defaultdict(float), defaultdict(set)
    for chain, n, src in zip(met.chain, _reads(met), met.sources):
        chrom, strand, introns = chain
        for intron in introns:
            key = (chrom, strand, intron)
            reads[key] += n
            samples[key] |= src
    return reads, {k: len(v) for k, v in samples.items()}


def _competition(reads: Dict) -> Tuple[Dict, Dict]:
    """Share among introns sharing a donor/acceptor; strongest near-identical intron relative to this one."""
    by_left, by_right, by_strand = defaultdict(float), defaultdict(float), defaultdict(list)
    for (chrom, strand, (left, right)), n in reads.items():
        by_left[(chrom, strand, left)] += n
        by_right[(chrom, strand, right)] += n
        by_strand[(chrom, strand)].append((left, right, n))
    share = {}
    for key, n in reads.items():
        chrom, strand, (left, right) = key
        pool = by_left[(chrom, strand, left)] + by_right[(chrom, strand, right)] - n
        share[key] = n / pool if pool > 0 else 0.0
    stronger = {}
    for (chrom, strand), items in by_strand.items():
        items.sort()
        lefts = np.array([i[0] for i in items])
        for left, right, n in items:
            lo = np.searchsorted(lefts, left - NEAR_JUNCTION_BP)
            hi = np.searchsorted(lefts, left + NEAR_JUNCTION_BP, side="right")
            best = 0.0
            for l2, r2, n2 in items[lo:hi]:
                if (l2, r2) != (left, right) and abs(r2 - right) <= NEAR_JUNCTION_BP and n2 > best:
                    best = n2
            stronger[(chrom, strand, (left, right))] = best / (n + 1.0)
    return share, stronger


_NO_FAMILY = dict(fam_n_parents=0, fam_child_parent_ratio=NONE_SENTINEL, fam_family_share=1.0,
                  fam_missing_5p=0, fam_missing_3p=0, fam_tss_extension=0.0, fam_tes_extension=0.0)


def _family(met: pd.DataFrame) -> pd.DataFrame:
    """Is the chain a contiguous sub-chain of a longer candidate chain? Relations to the top parent."""
    by_intron = defaultdict(list)
    chains = met.chain.to_dict()
    reads = _reads(met).to_dict()
    exons_of = met.exons.to_dict()
    for tid, (chrom, strand, introns) in chains.items():
        for intron in introns:
            by_intron[(chrom, strand, intron)].append(tid)
    rows = {}
    for tid, (chrom, strand, introns) in chains.items():
        n_int = len(introns)
        parents = []
        for other in by_intron[(chrom, strand, introns[0])]:
            other_introns = chains[other][2]
            if len(other_introns) <= n_int:
                continue
            k = other_introns.index(introns[0])
            if other_introns[k:k + n_int] == introns:
                parents.append((other, k, len(other_introns) - k - n_int))
        if not parents:
            rows[tid] = dict(_NO_FAMILY)
            continue
        parent, k, after = max(parents, key=lambda p: reads[p[0]])
        before_5p, after_3p = (k, after) if strand == "+" else (after, k)
        child_exons, parent_exons = exons_of[tid], exons_of[parent]
        left_ext = parent_exons[k][0] - child_exons[0][0]             # >0: child extends upstream (genomic)
        right_ext = child_exons[-1][1] - parent_exons[k + n_int][1]   # >0: child extends downstream (genomic)
        tss_ext, tes_ext = (left_ext, right_ext) if strand == "+" else (right_ext, left_ext)
        parent_reads = sum(reads[p[0]] for p in parents)
        rows[tid] = dict(fam_n_parents=len(parents),
                         fam_child_parent_ratio=np.log2((reads[tid] + 1.0) / (reads[parent] + 1.0)),
                         fam_family_share=(reads[tid] + 0.5) / (reads[tid] + parent_reads + 1.0),
                         fam_missing_5p=before_5p, fam_missing_3p=after_3p,
                         fam_tss_extension=float(tss_ext) if before_5p else 0.0,
                         fam_tes_extension=float(tes_ext) if after_3p else 0.0)
    return pd.DataFrame.from_dict(rows, orient="index")


def met_pool_features(met: pd.DataFrame, n_samples: int, genome_fasta: str) -> pd.DataFrame:
    reads, sample_support = _intron_support(met)
    share, stronger = _competition(reads)
    with _open_genome(genome_fasta) as fasta:
        motif = _motifs({(c, left, right) for (c, s, (left, right)) in reads}, fasta)
    rows = {}
    for tid, chain, exons in zip(met.index, met.chain, met.exons):
        chrom, strand, introns = chain
        keys = [(chrom, strand, i) for i in introns]
        mot = [motif[(chrom, left, right)] for left, right in introns]
        own, flip = (CANONICAL_PLUS, CANONICAL_MINUS) if strand == "+" else (CANONICAL_MINUS, CANONICAL_PLUS)
        intron_len = [right - left - 1 for left, right in introns]
        tx_exons = exons if strand == "+" else tuple(reversed(exons))
        exon_len = [e - s + 1 for s, e in tx_exons]
        junction_reads = np.array([reads[k] for k in keys])
        rows[tid] = dict(
            motif_frac_canonical=np.mean([m in own for m in mot]),
            motif_n_noncanonical=sum(m not in own for m in mot),
            motif_frac_canonical_flipped=np.mean([m in flip for m in mot]),
            motif_frac_gtag=np.mean([m == ("GTAG" if strand == "+" else "CTAC") for m in mot]),
            struct_n_introns=len(introns),
            struct_min_intron=min(intron_len), struct_max_intron_log=np.log10(max(intron_len) + 1),
            struct_min_internal_exon=min(exon_len[1:-1]) if len(exon_len) > 2 else NONE_SENTINEL,
            struct_first_exon=exon_len[0], struct_last_exon=exon_len[-1],
            junc_min_sample_frac=min(sample_support[k] for k in keys) / n_samples,
            junc_mean_sample_frac=np.mean([sample_support[k] for k in keys]) / n_samples,
            junc_min_reads_norm=np.log1p(junction_reads.min() / n_samples),
            junc_min_share=min(share[k] for k in keys),
            junc_mean_share=float(np.mean([share[k] for k in keys])),
            junc_max_stronger_near=max(stronger[k] for k in keys),
            junc_n_stronger_near=sum(stronger[k] > 1.0 for k in keys),
        )
    return pd.DataFrame.from_dict(rows, orient="index").join(_family(met))


# ============================================================================
# Shared and single-exon features
# ============================================================================

def common_pool_features(frame: pd.DataFrame, n_samples: int, clusters: pd.Series, cluster_reads: pd.Series,
                    cluster_max: pd.Series, cluster_size: pd.Series) -> pd.DataFrame:
    reads = _reads(frame)
    cl = clusters.reindex(frame.index)
    out = pd.DataFrame(index=frame.index)
    out["norm_src_frac"] = frame.n_source_samples / n_samples
    out["norm_reads_per_sample"] = np.log1p(reads / n_samples)
    out["norm_unique_per_sample"] = np.log1p(frame.unique_reads.fillna(0) / n_samples)
    out["norm_frac_samples_reads"] = frame.num_samples_with_reads.fillna(0) / n_samples
    out["ctx_cluster_share"] = reads / cluster_reads.reindex(cl).to_numpy().clip(min=1)
    out["ctx_ratio_to_max"] = np.log2((reads + 1) / (cluster_max.reindex(cl).to_numpy() + 1))
    out["ctx_cluster_size_log"] = np.log2(cluster_size.reindex(cl).to_numpy())
    return out


def set_pool_features(set_: pd.DataFrame, met: pd.DataFrame) -> pd.DataFrame:
    """Overlap of each single-exon candidate with multi-exon candidates (same and opposite strand).

    mono_reads_vs_multi is log2((reads+1)/(max overlapping same-strand multi-exon reads+1)); it takes
    NONE_SENTINEL when no overlapping multi-exon candidate has any reads (including zero-read
    overlaps). Model v2 was trained with this definition; do not change it without retraining.
    """
    trees = defaultdict(InterLap)
    met_reads = _reads(met)
    for tid, chrom, strand, exons in zip(met.index, met.chrom, met.strand, met.exons):
        trees[chrom].add((exons[0][0], exons[-1][1], strand, exons, met_reads[tid]))
    rows = {}
    for tid, chrom, strand, start, end, n in zip(set_.index, set_.chrom, set_.strand, set_.start, set_.end,
                                                 _reads(set_)):
        span = end - start + 1
        exonic, intronic, antisense, terminal, max_reads = 0, 0, 0, 0, 0.0
        hits = trees[chrom].find((start, end)) if chrom in trees else []
        for m_start, m_end, m_strand, exons, m_reads in hits:
            ov_exon = sum(max(0, min(end, e) - max(start, s) + 1) for s, e in exons)
            if m_strand != strand:
                antisense = max(antisense, ov_exon)
                continue
            ov_span = min(end, m_end) - max(start, m_start) + 1
            exonic = max(exonic, ov_exon)
            intronic = max(intronic, ov_span - ov_exon)
            last = exons[-1] if strand == "+" else exons[0]
            terminal = max(terminal, max(0, min(end, last[1]) - max(start, last[0]) + 1))
            max_reads = max(max_reads, m_reads)
        rows[tid] = dict(mono_exonic_frac=exonic / span, mono_intronic_frac=intronic / span,
                         mono_antisense_frac=antisense / span, mono_terminal_frac=terminal / span,
                         mono_reads_vs_multi=np.log2((n + 1) / (max_reads + 1)) if max_reads else NONE_SENTINEL)
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(SET_ONLY_FEATURES))


def build_pool_frames(met: pd.DataFrame, set_: pd.DataFrame, n_samples: int,
                      genome_fasta: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute pool features from candidate frames (see candidate_frame for required columns)."""
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if met.index.intersection(set_.index).size:
        raise ValueError("Multi-exon and single-exon candidate ids overlap")
    clusters = assign_clusters(met, set_)
    non_empty = [series for series in (_reads(met), _reads(set_)) if len(series)]
    all_reads = pd.concat(non_empty) if non_empty else pd.Series(dtype=float)
    cluster_reads = all_reads.groupby(clusters).sum()
    cluster_max = all_reads.groupby(clusters).max()
    cluster_size = clusters.value_counts()
    context = (n_samples, clusters, cluster_reads, cluster_max, cluster_size)
    if len(met):
        met_out = met_pool_features(met, n_samples, genome_fasta).join(common_pool_features(met, *context))
    else:
        met_out = pd.DataFrame(columns=list(MET_POOL_FEATURES))
    set_out = set_pool_features(set_, met).join(common_pool_features(set_, *context))
    met_out["cluster"] = clusters.reindex(met_out.index)
    set_out["cluster"] = clusters.reindex(set_out.index)
    return met_out, set_out


def compute_pool_features(multi_exon_transcripts: Mapping[str, Any],
                          single_exon_transcripts: Mapping[str, Any],
                          met_read_features: Mapping[str, Any],
                          set_read_features: Mapping[str, Any],
                          n_samples: int,
                          genome_fasta: str) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """
    Compute pool features for every merged candidate.

    Args:
        multi_exon_transcripts / single_exon_transcripts: transcript_id -> MergedTranscriptInfo
        met_read_features / set_read_features: transcript_id -> read feature record (dataclass or dict);
            candidates without an entry are treated as having no reads
        n_samples: number of input samples (normalisation denominator)
        genome_fasta: indexed (or indexable) genome FASTA

    Returns:
        (multi-exon features, single-exon features) as transcript_id -> {feature: value}
    """
    met = candidate_frame(multi_exon_transcripts, met_read_features, multi_exon=True)
    set_ = candidate_frame(single_exon_transcripts, set_read_features, multi_exon=False)
    met_out, set_out = build_pool_frames(met, set_, n_samples, genome_fasta)
    logger.info(f"Computed pool features for {len(met_out)} multi-exon and {len(set_out)} single-exon candidates")
    to_dict = lambda frame, cols: {  # noqa: E731
        tid: {c: float(v) for c, v in zip(cols, values)}
        for tid, values in zip(frame.index, frame[list(cols)].to_numpy(dtype=float))
    }
    return to_dict(met_out, MET_POOL_FEATURES), to_dict(set_out, SET_POOL_FEATURES)


def pool_cache_signature(n_samples: int, genome_fasta: str, multi_exon_transcripts: Mapping,
                         single_exon_transcripts: Mapping, met_read_features: Mapping,
                         set_read_features: Mapping) -> Dict[str, Any]:
    """Inputs that determine pool features; a cached result is valid only if this matches."""
    genome = Path(genome_fasta).resolve()
    stat = genome.stat()
    read_total = sum(_read_value(r, "total_reads") for r in met_read_features.values())
    read_total += sum(_read_value(r, "total_reads") for r in set_read_features.values())
    return {"n_samples": int(n_samples), "genome": str(genome), "genome_size": stat.st_size,
            "genome_mtime_ns": stat.st_mtime_ns, "n_multi": len(multi_exon_transcripts),
            "n_single": len(single_exon_transcripts), "n_met_records": len(met_read_features),
            "n_set_records": len(set_read_features), "total_reads": read_total}


def merge_feature_records(read_features: Mapping[str, Any], pool_features: Mapping[str, Mapping[str, float]]) -> Dict[str, Dict[str, Any]]:
    """Combine read-feature records (dataclasses) with pool features into plain dicts per transcript."""
    merged = {}
    for tid, record in read_features.items():
        if is_dataclass(record):
            base = {f.name: getattr(record, f.name) for f in fields(record) if f.name not in NON_FEATURE_FIELDS}
        else:
            base = {k: v for k, v in dict(record).items() if k not in NON_FEATURE_FIELDS}
        base.update(pool_features.get(tid, {}))
        merged[tid] = base
    return merged
