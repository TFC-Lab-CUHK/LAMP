"""
Train a LAMP model (v2): bagged PU models over read-alignment and candidate-pool features.

  * Mordelet-Vert bagging PU learning (lamp.core.bagged_pu).
  * Candidate-pool features (lamp.feature_extraction.pool_features); read and sample counts are
    normalised by the number of samples so that the model transfers across cohort sizes; the
    assembly-support fraction is not used, to keep sample-specific (rare) isoforms.
  * Single-exon positives exclude pseudogenes and short structural RNAs.
  * One model and one decision cutoff per transcript class (multi-exon, single-exon).
"""

import gzip
import logging
import re
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from interlap import InterLap

from lamp.common.model_io import BUNDLED_MODEL, load_model_bundle, save_model_bundle
from lamp.core.bagged_pu import MODEL_VERSION, train_bagged_pu, validate_cutoff
from lamp.feature_extraction.met_processing import MultiExonTranscriptFeatures
from lamp.feature_extraction.pool_features import (
    CTX_FEATURES,
    MET_POOL_FEATURES,
    NORM_FEATURES,
    SET_ONLY_FEATURES,
    compute_pool_features,
    merge_feature_records,
)
from lamp.feature_extraction.set_processing import SingleExonTranscriptFeatures
from lamp.training.cutoffs import (
    DEFAULT_MET_CUTOFF,
    DEFAULT_SET_CUTOFF,
    MIN_MET_POSITIVES,
    MIN_SET_POSITIVES,
    held_out_chromosome,
    select_cutoffs,
)
from lamp.training.identify_positives import identify_positives_from_gtf

logger = logging.getLogger(__name__)

RAW_COUNT_FEATURES = ("total_reads", "unique_reads", "num_samples_with_reads")
NON_FEATURE_FIELDS = ("transcript_id", "samples_with_support")
MIN_TRAINING_POSITIVES = 2  # train_bagged_pu needs at least two positives per model
EXCLUDED_POOL_FEATURES = ("norm_src_frac",)

SHORT_RNA_BIOTYPES = frozenset({
    "miRNA", "pre_miRNA", "snRNA", "snoRNA", "misc_RNA", "scaRNA", "rRNA", "tRNA", "sRNA", "scRNA",
    "Mt_tRNA", "Mt_rRNA", "ribozyme", "vault_RNA", "Y_RNA", "snoRNA_gene"})
TRANSCRIPT_FEATURE_TYPES = frozenset({
    "transcript", "mRNA", "ncRNA", "miRNA", "pre_miRNA", "pseudogene", "snoRNA", "snRNA", "tRNA", "rRNA",
    "lnc_RNA", "lncRNA"})


def v2_feature_names(kind: str) -> List[str]:
    """Model v2 feature order for 'met' or 'set' (as in the bundled models)."""
    if kind == "met":
        read_cls = MultiExonTranscriptFeatures
        pool = [f for f in MET_POOL_FEATURES if f not in EXCLUDED_POOL_FEATURES]
    elif kind == "set":
        read_cls = SingleExonTranscriptFeatures
        pool = ([f for f in NORM_FEATURES if f not in EXCLUDED_POOL_FEATURES]
                + list(CTX_FEATURES) + list(SET_ONLY_FEATURES))
    else:
        raise ValueError(f"kind must be 'met' or 'set', got {kind!r}")
    excluded = set(NON_FEATURE_FIELDS) | set(RAW_COUNT_FEATURES)
    read = [f.name for f in fields(read_cls) if f.name not in excluded]
    return read + pool


def is_clean_biotype(biotype: str) -> bool:
    return "pseudogene" not in biotype and biotype not in SHORT_RNA_BIOTYPES


def single_exon_biotypes(gtf_file: str) -> Dict[str, tuple]:
    """{transcript_id: (chrom, strand, start, end, biotype)} for single-exon transcripts of a GTF."""
    opener = gzip.open if str(gtf_file).endswith(".gz") else open
    exons, biotype = defaultdict(list), {}
    tid_re = re.compile(r'transcript_id "([^"]+)"')
    type_re = re.compile(r'transcript_(?:type|biotype) "([^"]+)"')
    with opener(gtf_file, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != 9:
                continue
            match = tid_re.search(cols[8])
            if match is None:
                continue
            if cols[2] == "exon":
                exons[match.group(1)].append((cols[0], cols[6], int(cols[3]), int(cols[4])))
            elif cols[2] in TRANSCRIPT_FEATURE_TYPES:
                found = type_re.search(cols[8])
                biotype[match.group(1)] = found.group(1) if found else cols[2]
    return {tid: (*ex[0], biotype.get(tid, "unknown")) for tid, ex in exons.items() if len(ex) == 1}


def clean_single_exon_positives(positive_gtf_file: str, single_exon_transcripts: Mapping,
                                set_positive_ids: Set[str]) -> Set[str]:
    """Keep single-exon positives whose best-overlapping reference transcript has a clean biotype."""
    trees = defaultdict(InterLap)
    for chrom, strand, start, end, btype in single_exon_biotypes(positive_gtf_file).values():
        trees[(chrom, strand)].add((start, end, btype))
    clean = set()
    for tid in set_positive_ids:
        tx = single_exon_transcripts[tid]
        best, best_type = 0.0, None
        for ref_start, ref_end, btype in trees[(tx.chromosome, tx.strand)].find((tx.start, tx.end)):
            overlap = min(ref_end, tx.end) - max(ref_start, tx.start)
            shorter = min(ref_end - ref_start, tx.end - tx.start)
            if shorter > 0 and overlap / shorter > best:
                best, best_type = overlap / shorter, btype
        if best_type is not None and is_clean_biotype(best_type):
            clean.add(tid)
    logger.info(f"Single-exon positives after biotype cleaning: {len(clean)}/{len(set_positive_ids)}")
    return clean


def _training_frame(records: Mapping[str, Mapping], transcripts: Mapping, positives: Set[str],
                    exclude_chromosomes: Sequence[str]) -> pd.DataFrame:
    excluded = set(exclude_chromosomes)
    ordered = [tid for tid in transcripts if tid in records and transcripts[tid].chromosome not in excluded]
    if not ordered:
        return pd.DataFrame({"label": pd.Series(dtype=bool)})
    frame = pd.DataFrame.from_records([records[tid] for tid in ordered], index=ordered)
    frame["label"] = frame.index.isin(positives)
    return frame


def _bundled_single_exon_model(reason: str, bundle_path: Union[str, Path]):
    """The single-exon model shipped with LAMP, for training data without usable single-exon candidates."""
    logger.warning(f"Cannot train a single-exon model ({reason}); using the single-exon model of "
                   f"{Path(bundle_path).name} shipped with LAMP")
    model = load_model_bundle(bundle_path)["set_model"]
    model.training_metadata = {**model.training_metadata, "threshold_source": f"bundled model ({reason})"}
    model.performance_primary = {**model.performance_primary, "threshold_source": f"bundled model ({reason})"}
    return model


def train_v2_bundle(met_features: Mapping, set_features: Mapping, met_transcripts: Mapping,
                    set_transcripts: Mapping, positive_gtf_file: str, genome_fasta: str, n_samples: int,
                    output_model: str, met_cutoff: Optional[float] = None,
                    set_cutoff: Optional[float] = None, n_bags: int = 25,
                    unlabeled_multiplier: float = 1.0, seed: int = 42,
                    exclude_chromosomes: Sequence[str] = (), clean_set_positives: bool = True,
                    overlap_threshold: float = 0.5, n_jobs: int = -1,
                    extra_metadata: Optional[Dict] = None, check_positives: bool = True,
                    fallback_model: Union[str, Path] = BUNDLED_MODEL) -> Dict:
    """
    Train and save a LAMP v2 model bundle.

    Args:
        met_features / set_features: transcript_id -> read feature record (from feature extraction)
        met_transcripts / set_transcripts: transcript_id -> MergedTranscriptInfo for the whole candidate pool
        positive_gtf_file: GTF of trusted transcripts defining positives (e.g. GENCODE high-confidence)
        genome_fasta: genome used for splice-motif features
        n_samples: number of input samples of the training cohort
        met_cutoff / set_cutoff: decision cutoffs stored in the bundle; when not given, they are chosen on a
            held-out chromosome (see lamp.training.cutoffs)
        n_bags: number of bags per model
        unlabeled_multiplier: unlabeled draw size per bag relative to the number of positives
        seed: base random seed
        exclude_chromosomes: chromosomes withheld from training
        clean_set_positives: drop pseudogenes and short structural RNAs from single-exon positives
        overlap_threshold: single-exon overlap required to match a reference transcript
        n_jobs: XGBoost threads per bag
        extra_metadata: extra entries for training_metadata
        check_positives: check the positive counts first (skip if check_training_positives already ran)
        fallback_model: bundled model whose single-exon model is used if no single-exon model can be trained
    """
    for name, value in (("met_cutoff", met_cutoff), ("set_cutoff", set_cutoff)):
        if value is not None:
            validate_cutoff(name, value)
    matches, train_positives = _match_positives(positive_gtf_file, met_transcripts, set_transcripts,
                                                overlap_threshold, clean_set_positives)
    if check_positives:
        _check_positive_counts(train_positives, {"met": met_transcripts, "set": set_transcripts},
                               exclude_chromosomes)

    met_pool, set_pool = compute_pool_features(met_transcripts, set_transcripts, met_features, set_features,
                                               n_samples=n_samples, genome_fasta=genome_fasta)
    records = {"met": merge_feature_records(met_features, met_pool), "set": merge_feature_records(set_features, set_pool)}
    transcripts = {"met": met_transcripts, "set": set_transcripts}
    bagging = dict(n_bags=n_bags, unlabeled_multiplier=unlabeled_multiplier, seed=seed, n_jobs=n_jobs)

    if met_cutoff is None or set_cutoff is None:
        selection = _select_cutoffs_on_held_out_chromosome(records, transcripts, train_positives, matches,
                                                           positive_gtf_file, exclude_chromosomes, bagging,
                                                           met_cutoff=met_cutoff)
        chosen = {"met": met_cutoff if met_cutoff is not None else selection["met"]["cutoff"],
                  "set": set_cutoff if set_cutoff is not None else selection["set"]["cutoff"]}
        selection["user_specified"] = [k for k, v in (("met", met_cutoff), ("set", set_cutoff)) if v is not None]
    else:
        selection = {"method": "user-specified"}
        chosen = {"met": met_cutoff, "set": set_cutoff}

    metadata = {"model_version": MODEL_VERSION, "n_samples": n_samples, "positive_gtf": Path(positive_gtf_file).name,
                "exclude_chromosomes": list(exclude_chromosomes), "clean_set_positives": clean_set_positives,
                "cutoff_selection": selection, **(extra_metadata or {})}
    models, counts = {}, {}
    kind_names = {"met": "multi-exon", "set": "single-exon"}
    for kind in ("met", "set"):
        frame = _training_frame(records[kind], transcripts[kind], train_positives[kind], exclude_chromosomes)
        counts[kind] = int(frame.label.sum())
        n_unlabeled = len(frame) - counts[kind]
        if counts[kind] < MIN_TRAINING_POSITIVES or n_unlabeled < 1:
            reason = (f"{counts[kind]} positive and {n_unlabeled} unlabeled {kind_names[kind]} candidates with read "
                      "support")
            if kind == "set":
                models[kind] = _bundled_single_exon_model(reason, fallback_model)
                continue
            raise ValueError(f"Cannot train the multi-exon model: {reason}")
        logger.info(f"[{kind.upper()}] training rows {len(frame)}, positives {counts[kind]}, cutoff {chosen[kind]:.4f}")
        models[kind] = train_bagged_pu(frame, frame.label.to_numpy(), v2_feature_names(kind), cutoff=chosen[kind],
                                       metadata={**metadata, "class": kind,
                                                 "threshold_source": _threshold_source(selection, kind)},
                                       **bagging)
    path = save_model_bundle({"met_model": models["met"], "set_model": models["set"]}, output_model)
    return {"models": models, "n_positives": counts, "cutoff_selection": selection, "trained_model_path": path}


def _match_positives(positive_gtf_file: str, met_transcripts: Mapping, set_transcripts: Mapping,
                     overlap_threshold: float, clean_set_positives: bool) -> Tuple[Dict[str, Set[str]], Dict]:
    """Candidates matching the positive GTF, and the subset used as training positives."""
    positives = identify_positives_from_gtf(positive_gtf_file=positive_gtf_file,
                                            multi_exon_transcripts=met_transcripts,
                                            single_exon_transcripts=set_transcripts,
                                            overlap_threshold=overlap_threshold)
    matches = {"met": set(positives["met"]), "set": set(positives["set"])}
    train_positives = dict(matches)
    if clean_set_positives:
        train_positives["set"] = clean_single_exon_positives(positive_gtf_file, set_transcripts, matches["set"])
    return matches, train_positives


def check_training_positives(positive_gtf_file: str, met_transcripts: Mapping, set_transcripts: Mapping,
                             overlap_threshold: float = 0.5, exclude_chromosomes: Sequence[str] = (),
                             clean_set_positives: bool = True) -> None:
    """Raise ValueError if either model would have too few positives; needs only the candidates, not reads."""
    _, train_positives = _match_positives(positive_gtf_file, met_transcripts, set_transcripts, overlap_threshold,
                                          clean_set_positives)
    _check_positive_counts(train_positives, {"met": met_transcripts, "set": set_transcripts}, exclude_chromosomes)


def _check_positive_counts(positives: Mapping[str, Set[str]], transcripts: Mapping[str, Mapping],
                           exclude_chromosomes: Sequence[str]) -> None:
    """Stop before any training if the multi-exon model would have too few positives; warn about small counts.

    Too few single-exon positives is not an error: the single-exon model shipped with LAMP is used instead.
    """
    excluded = set(exclude_chromosomes)
    for kind, name, enough in (("met", "multi-exon", MIN_MET_POSITIVES), ("set", "single-exon", MIN_SET_POSITIVES)):
        matched = [tid for tid in positives[kind] if tid in transcripts[kind]]
        n = sum(1 for tid in matched if transcripts[kind][tid].chromosome not in excluded)
        if n >= enough:
            continue
        if n >= MIN_TRAINING_POSITIVES:
            logger.warning(f"Only {n} {name} candidates match --positive-gtf; the {name} model may be unreliable")
        elif kind == "set":
            logger.warning(f"{n} single-exon candidates match --positive-gtf; the single-exon model shipped with "
                           "LAMP will be used")
        elif len(matched) > n:
            raise ValueError(f"{n} multi-exon candidates match --positive-gtf outside --exclude-chromosomes "
                             f"({len(matched)} in total); at least {MIN_TRAINING_POSITIVES} are needed to train the "
                             "multi-exon model")
        else:
            raise ValueError(f"{n} multi-exon candidates match --positive-gtf; at least {MIN_TRAINING_POSITIVES} "
                             "are needed to train the multi-exon model. Check that --positive-gtf contains "
                             "multi-exon transcripts expressed in these samples, with the chromosome names of the "
                             "assemblies")


def _select_cutoffs_on_held_out_chromosome(records: Dict, transcripts: Dict, train_positives: Dict, matches: Dict,
                                           positive_gtf_file: str, exclude_chromosomes: Sequence[str],
                                           bagging: Dict, met_cutoff: Optional[float] = None) -> Dict:
    """Train without the chromosome holding the most positive transcripts, score it and apply the cutoff standard."""
    candidate_chromosomes = {tx.chromosome for kind in transcripts for tx in transcripts[kind].values()}
    chrom = held_out_chromosome(positive_gtf_file, exclude=exclude_chromosomes,
                                candidate_chromosomes=candidate_chromosomes)
    held_out = {}
    for kind, default in (("met", DEFAULT_MET_CUTOFF), ("set", DEFAULT_SET_CUTOFF)):
        ids = [tid for tid, tx in transcripts[kind].items() if tid in records[kind] and tx.chromosome == chrom]
        scores = np.zeros(0)
        withheld = {*exclude_chromosomes, chrom}
        if not any(tx.chromosome not in withheld for tx in transcripts[kind].values()):
            logger.warning(f"No {kind.upper()} candidates outside {chrom}: cannot hold it out for cutoff selection")
            ids = []
        elif chrom is not None and ids:
            frame = _training_frame(records[kind], transcripts[kind], train_positives[kind], sorted(withheld))
            try:
                model = train_bagged_pu(frame, frame.label.to_numpy(), v2_feature_names(kind), cutoff=default,
                                        **bagging)
            except ValueError as error:  # too few positives or unlabeled candidates on the other chromosomes
                logger.warning(f"Cannot train without {chrom} for cutoff selection: {error}")
                ids = []
            else:
                test = pd.DataFrame.from_records([records[kind][tid] for tid in ids], index=ids)
                X = test.reindex(columns=model.feature_names_primary).fillna(0).to_numpy(dtype=float)
                scores = model.model_primary.predict_proba(X)[:, 1]
        held_out[kind] = (scores, np.isin(ids, list(matches[kind])) if ids else np.zeros(0, dtype=bool))
    selection = select_cutoffs(*held_out["met"], *held_out["set"], met_cutoff=met_cutoff)
    selection["method"] = "held-out chromosome"
    selection["held_out_chromosome"] = chrom
    if chrom is None:
        logger.warning("No chromosome with positive transcripts can be held out for cutoff selection")
    where = f"held-out {chrom}" if chrom is not None else "no held-out chromosome"
    for kind in ("met", "set"):
        s = selection[kind]
        tag = " [user-specified]" if s.get("user_specified") else (" [default]" if s["fallback"] else "")
        logger.info(f"[{kind.upper()}] {where}: cutoff {s['cutoff']:.4f}, recall {s['recall']:.3f}, "
                    f"precision {s['precision']:.3f} ({s['positives']} positives / {s['candidates']} candidates)"
                    + tag)
    return selection


def _threshold_source(selection: Dict, kind: str) -> str:
    if selection.get("method") == "user-specified" or kind in selection.get("user_specified", ()):
        return "user-specified"
    if selection[kind]["fallback"]:
        return f"default ({selection[kind]['reason']})"
    if kind == "met":
        return f"held-out chromosome {selection['held_out_chromosome']}: multi-exon recall 0.90"
    return f"held-out chromosome {selection['held_out_chromosome']}: precision matched to multi-exon"
