"""
Decision cutoffs chosen on a held-out chromosome.

The chromosome with the most transcripts in the positive GTF is withheld from a first training run and scored by
the resulting model. Candidates matching the positive GTF count as positives:

- multi-exon cutoff: the score that keeps 90% of the held-out multi-exon positives (recall 0.90);
- single-exon cutoff: the lowest score at which single-exon precision reaches the multi-exon precision at the
  multi-exon cutoff.

With too few held-out positives, the default cutoffs are used instead.
"""

import logging
import math
import re
from collections import defaultdict
from typing import Dict, Iterable, Optional

import numpy as np

from lamp.common.utils import natural_sort_key, open_text

logger = logging.getLogger(__name__)

DEFAULT_MET_CUTOFF = 0.35
DEFAULT_SET_CUTOFF = 0.70
TARGET_MET_RECALL = 0.90
MIN_MET_POSITIVES = 50
MIN_SET_POSITIVES = 20
_TRANSCRIPT_ID = re.compile(r'transcript_id "([^"]+)"')


def held_out_chromosome(positive_gtf_file: str, exclude: Iterable[str] = (),
                        candidate_chromosomes: Optional[Iterable[str]] = None) -> Optional[str]:
    """Chromosome with the most transcripts in the positive GTF (ties: natural chromosome order).

    Chromosomes in ``exclude`` are skipped; with ``candidate_chromosomes``, only those chromosomes are considered.
    """
    excluded = set(exclude)
    allowed = None if candidate_chromosomes is None else set(candidate_chromosomes)
    transcripts = defaultdict(set)
    with open_text(positive_gtf_file) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 9)
            if len(fields) < 9 or fields[2] not in ("exon", "transcript") or fields[0] in excluded:
                continue
            if allowed is not None and fields[0] not in allowed:
                continue
            match = _TRANSCRIPT_ID.search(fields[8])
            if match:
                transcripts[fields[0]].add(match.group(1))
    if not transcripts:
        return None
    return min(transcripts, key=lambda chrom: (-len(transcripts[chrom]), natural_sort_key(chrom)))


def precision_at(scores: np.ndarray, labels: np.ndarray, cutoff: float) -> float:
    kept = scores >= cutoff
    return float(labels[kept].mean()) if kept.any() else float("nan")


def recall_at(scores: np.ndarray, labels: np.ndarray, cutoff: float) -> float:
    return float((scores[labels] >= cutoff).mean()) if labels.any() else float("nan")


def cutoff_for_recall(scores: np.ndarray, labels: np.ndarray, recall: float) -> float:
    """Highest cutoff that keeps at least ``recall`` of the positives."""
    positive_scores = np.sort(scores[labels])[::-1]
    if len(positive_scores) == 0:
        raise ValueError("no positives to compute a recall cutoff")
    return float(positive_scores[math.ceil(recall * len(positive_scores)) - 1])


def lowest_cutoff_with_precision(scores: np.ndarray, labels: np.ndarray, target: float) -> Optional[float]:
    """Lowest cutoff whose precision is at least ``target`` (None if no cutoff reaches it)."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    kept = np.arange(1, len(sorted_scores) + 1)
    group_ends = np.r_[np.nonzero(sorted_scores[1:] != sorted_scores[:-1])[0], len(sorted_scores) - 1]
    precision = np.cumsum(sorted_labels)[group_ends] / kept[group_ends]
    reachable = precision >= target
    return float(sorted_scores[group_ends][reachable].min()) if reachable.any() else None


def _within_unit_interval(cutoff: float) -> float:
    return float(min(max(cutoff, 1e-6), 1 - 1e-6))


def select_cutoffs(met_scores: np.ndarray, met_labels: np.ndarray, set_scores: np.ndarray, set_labels: np.ndarray,
                   recall: float = TARGET_MET_RECALL, met_cutoff: Optional[float] = None) -> Dict[str, Dict]:
    """Apply the cutoff standard to held-out scores; returns the cutoffs with their held-out metrics.

    With ``met_cutoff`` given, the multi-exon cutoff is kept and the single-exon cutoff matches its precision.
    """
    met_scores, set_scores = np.asarray(met_scores, float), np.asarray(set_scores, float)
    met_labels, set_labels = np.asarray(met_labels, bool), np.asarray(set_labels, bool)
    met = {"candidates": int(len(met_scores)), "positives": int(met_labels.sum()), "fallback": False}
    single = {"candidates": int(len(set_scores)), "positives": int(set_labels.sum()), "fallback": False}

    too_few = f"{met['positives']} held-out multi-exon positives (< {MIN_MET_POSITIVES})"
    if met_cutoff is not None:
        met.update(cutoff=float(met_cutoff), user_specified=True)
        if met["positives"] < MIN_MET_POSITIVES:
            met.update(fallback=True, reason=too_few)
    elif met["positives"] < MIN_MET_POSITIVES:
        met.update(cutoff=DEFAULT_MET_CUTOFF, fallback=True, reason=too_few)
    else:
        met["cutoff"] = _within_unit_interval(cutoff_for_recall(met_scores, met_labels, recall))
    met["recall"] = recall_at(met_scores, met_labels, met["cutoff"])
    met["precision"] = precision_at(met_scores, met_labels, met["cutoff"])

    if met["fallback"]:
        single.update(cutoff=DEFAULT_SET_CUTOFF, fallback=True, reason="no multi-exon precision to match")
    elif np.isnan(met["precision"]):
        single.update(cutoff=DEFAULT_SET_CUTOFF, fallback=True,
                      reason="no held-out multi-exon candidate reaches the multi-exon cutoff")
    elif single["positives"] < MIN_SET_POSITIVES:
        single.update(cutoff=DEFAULT_SET_CUTOFF, fallback=True,
                      reason=f"{single['positives']} held-out single-exon positives (< {MIN_SET_POSITIVES})")
    else:
        single["target_precision"] = met["precision"]
        cutoff = lowest_cutoff_with_precision(set_scores, set_labels, met["precision"])
        if cutoff is None:
            single.update(cutoff=DEFAULT_SET_CUTOFF, fallback=True,
                          reason=f"single-exon precision never reaches {met['precision']:.3f}")
        else:
            single["cutoff"] = _within_unit_interval(cutoff)
    single["recall"] = recall_at(set_scores, set_labels, single["cutoff"])
    single["precision"] = precision_at(set_scores, set_labels, single["cutoff"])

    for name, result in (("multi-exon", met), ("single-exon", single)):
        if result["fallback"] and not result.get("user_specified"):
            logger.warning(f"Using the default {name} cutoff {result['cutoff']:.2f}: {result['reason']}")
    return {"met": met, "set": single}
