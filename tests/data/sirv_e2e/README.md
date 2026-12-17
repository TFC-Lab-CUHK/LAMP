# SIRV end-to-end fixture

Small, fast input for `tests/test_e2e_sirv.py` (about 4 s per run).

| File | Source |
|---|---|
| `SIRV_isoforms_multi-fasta_170612a.fasta` | Lexogen SIRV isoform sequences (SIRV set, release 170612a) |
| `SIRV_isoforms_multi-fasta-annotation_C_170612a.gtf` | Lexogen SIRV annotation, set C (used as both sample assemblies) |
| `SRR6058583_first3000.fastq.gz`, `SRR6058584_first3000.fastq.gz` | First 3,000 reads of SRA runs SRR6058583 / SRR6058584 (`head -12000`, `gzip -9 -n`) |

`expected/` holds the outputs of LAMP 1.1.0 for:

```bash
lamp --gtf-files SIRV_isoforms_multi-fasta-annotation_C_170612a.gtf SIRV_isoforms_multi-fasta-annotation_C_170612a.gtf \
     --fastq-files SRR6058583_first3000.fastq.gz SRR6058584_first3000.fastq.gz \
     --sample-ids SRR6058583 SRR6058584 --genome SIRV_isoforms_multi-fasta_170612a.fasta \
     --output out/merged.gtf --threads 2 --no-cleanup
```

`expected/lamp_prediction.tsv` is sorted by transcript ID (natural order). The outputs do not depend on `--threads`.
Only regenerate `expected/` for an intentional change of pipeline output, and record why in the commit message.
