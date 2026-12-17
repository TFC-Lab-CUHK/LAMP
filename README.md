# LAMP: Long-read Transcriptome Assembly Merge Platform

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25320932.svg)](https://doi.org/10.5281/zenodo.25320932)

LAMP merges long-read transcriptome assemblies from several samples into one high-confidence transcript annotation.
Give it one assembly (GTF) and the reads of each sample, plus the reference genome; it returns a merged GTF.

What it does:

- merges redundant transcripts across samples;
- maps each sample's reads to the merged transcripts and measures their support;
- scores every transcript with a pretrained model and keeps the confident ones;
- removes low-expression and truncated fragments;
- refines transcript 3' ends from the read ends.

It works with Oxford Nanopore direct RNA, Oxford Nanopore cDNA and PacBio data.

## Installation

Requirements: Linux, and conda or mamba. The environment includes Python, minimap2 and pychopper.

```bash
git clone https://github.com/TFC-Lab-CUHK/LAMP.git
cd LAMP
mamba env create -f env.yml      # or: conda env create -f env.yml
conda activate LAMP
pip install .
lamp --help
```

## Quick test

A small dataset is included (SIRV spike-in transcripts, 3,000 reads from each of two samples). From the `LAMP`
folder:

```bash
lamp --gtf-files tests/data/sirv_e2e/SIRV_isoforms_multi-fasta-annotation_C_170612a.gtf \
                 tests/data/sirv_e2e/SIRV_isoforms_multi-fasta-annotation_C_170612a.gtf \
     --fastq-files tests/data/sirv_e2e/SRR6058583_first3000.fastq.gz \
                   tests/data/sirv_e2e/SRR6058584_first3000.fastq.gz \
     --sample-ids SRR6058583 SRR6058584 \
     --genome tests/data/sirv_e2e/SIRV_isoforms_multi-fasta_170612a.fasta \
     --output test_run/merged.gtf --threads 2
```

It takes a few seconds and writes 45 transcripts to `test_run/merged.gtf`, the same as
`tests/data/sirv_e2e/expected/merged.gtf`.

## Usage

```bash
lamp \
    --gtf-files sample1.gtf sample2.gtf sample3.gtf \
    --fastq-files sample1.fastq.gz sample2.fastq.gz sample3.fastq.gz \
    --genome genome.fa \
    --output results/merged.gtf \
    --threads 16
```

GTF and read files are matched by position, one of each per sample. Reads can be FASTQ or FASTA, plain or
gzip-compressed; the genome can be plain or gzip-compressed FASTA.

### Sequencing platform

Choose your data type with `--platform`:

| `--platform` | Data |
|--------------|------|
| `ont-drna` (default) | Oxford Nanopore direct RNA |
| `ont-cdna` | Oxford Nanopore cDNA; also give the kit, e.g. `--cdna-kit PCS114` |
| `pacbio` | PacBio Iso-Seq, full-length (FLNC) reads |

For Nanopore cDNA, LAMP orients the reads with pychopper. If you have already done that, use `--reads-oriented`
instead of `--cdna-kit`.

### Common options

| Option | Default | Description |
|--------|---------|-------------|
| `--threads` | all CPUs | CPU threads |
| `--sample-ids` | GTF file names | One name per sample |
| `--label` | LAMP | Prefix of gene and transcript IDs |
| `--met-min-score`, `--set-min-score` | from the model | Score cutoffs for multi-exon and single-exon transcripts; raise them (e.g. 0.50 and 0.85) for higher precision |
| `--min-expr-frac` | 0.05 | Minimum expression relative to the most expressed transcript of the locus |
| `--no-cleanup` | off | Keep the intermediate files |
| `--resume` | off | With `--no-cleanup` before: skip the steps a previous run with the same inputs completed |

`lamp --help` lists all options.

## Output

Next to `--output` (here `results/merged.gtf`):

- `merged.gtf`: the merged high-confidence transcripts. Genes and transcripts are named `LAMP.1`, `LAMP.1.1`, ...;
  `n_samples` gives the number of samples supporting a transcript.
- `merged.log`: the run log.
- `merged_intermediate/` (only with `--no-cleanup`): intermediate files, including `lamp_prediction.tsv` with the
  score and filter decisions of every candidate transcript.

## Training a model on your own data

`lamp-train` trains a model from your samples and a GTF of trusted transcripts (for example GENCODE
high-confidence transcripts):

```bash
lamp-train \
    --gtf-files sample1.gtf sample2.gtf \
    --fastq-files sample1.fastq.gz sample2.fastq.gz \
    --genome genome.fa \
    --output-dir my_model \
    --train-model \
    --positive-gtf trusted_transcripts.gtf

lamp ... --model my_model/models/pretrained_model.zip
```

`lamp-train --help` lists all options.

## License

MIT License. See [LICENSE](LICENSE).

## Support

Report problems at [https://github.com/TFC-Lab-CUHK/LAMP/issues](https://github.com/TFC-Lab-CUHK/LAMP/issues), with the LAMP
version (`lamp --version`), the command, the error message and the log file. Contact: jizhouzhang@cuhk.edu.hk

## Version history

- **1.1.0** (December 2026): models for Nanopore cDNA and PacBio data; `lamp-train` for custom models; faster read mapping; input
  checks before a run starts.
- **1.0.0** (December 2025): first release.
