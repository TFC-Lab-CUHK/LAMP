"""
Transcript Loci Grouping Module
Groups transcripts by genomic loci using donor/acceptor site sharing for multi-exon transcripts
and coordinate overlap for single-exon transcripts.
"""

import logging
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

from interlap import InterLap

from lamp.common.types import ExonInfo
from lamp.common.utils import (
    check_pickle_md5,
    create_gtf_exon_entry,
    create_gtf_transcript_entry,
    format_gtf_line,
    load_pickle,
    save_pickle,
)

logger = logging.getLogger(__name__)


class TranscriptLociGrouper:
    """Groups transcripts into genomic loci based on splice site sharing and coordinate overlap"""
    
    def __init__(self, prefix: str = "LAMP", output_dir: str = ".", resume: bool = False):
        """
        Initialize the loci grouper
        
        Args:
            prefix: Prefix for locus IDs
            output_dir: Directory for the cached grouping results
            resume: Reuse cached grouping results when they are valid
        """
        self.prefix = prefix
        self.resume = resume
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.transcript_info = self.output_dir / "transcript_info.pkl"
        self.collapsed_gtf = self.output_dir / "collapsed_transcripts.gtf"
        
    def _extract_splice_sites(self, transcript_info) -> Tuple[Set[str], Set[str]]:
        """Extract donor and acceptor sites from transcript exon structure"""
        if len(transcript_info.exons) < 2:
            return set(), set()
        
        donors = set()
        acceptors = set()
        exons = sorted(transcript_info.exons, key=lambda x: x.start)
        
        for i in range(len(exons) - 1):
            donor_coord = exons[i].end
            acceptor_coord = exons[i + 1].start
            
            # Create strand-aware splice site IDs
            donor_id = f"{transcript_info.chromosome}:{donor_coord}:{transcript_info.strand}:donor"
            acceptor_id = f"{transcript_info.chromosome}:{acceptor_coord}:{transcript_info.strand}:acceptor"
            
            donors.add(donor_id)
            acceptors.add(acceptor_id)
        
        return donors, acceptors
    
    def _build_splice_site_graph(self, multi_exon_merged: Dict) -> Dict[str, Set[str]]:
        """Build a graph of transcripts connected by shared splice sites"""
        # Map splice sites to transcripts
        donor_to_transcripts = defaultdict(set)
        acceptor_to_transcripts = defaultdict(set)
        
        for transcript_id, transcript_info in multi_exon_merged.items():
            donors, acceptors = self._extract_splice_sites(transcript_info)
            
            for donor in donors:
                donor_to_transcripts[donor].add(transcript_id)
            for acceptor in acceptors:
                acceptor_to_transcripts[acceptor].add(transcript_id)
        
        # Build transcript adjacency graph
        transcript_graph = defaultdict(set)
        
        for transcript_id in multi_exon_merged.keys():
            transcript_graph[transcript_id] = set()
        
        # Connect transcripts that share any donor site
        for donor, transcripts in donor_to_transcripts.items():
            transcript_list = list(transcripts)
            for i in range(len(transcript_list)):
                for j in range(i + 1, len(transcript_list)):
                    t1, t2 = transcript_list[i], transcript_list[j]
                    transcript_graph[t1].add(t2)
                    transcript_graph[t2].add(t1)
        
        # Connect transcripts that share any acceptor site
        for acceptor, transcripts in acceptor_to_transcripts.items():
            transcript_list = list(transcripts)
            for i in range(len(transcript_list)):
                for j in range(i + 1, len(transcript_list)):
                    t1, t2 = transcript_list[i], transcript_list[j]
                    transcript_graph[t1].add(t2)
                    transcript_graph[t2].add(t1)
        
        return transcript_graph
    
    def _find_connected_components(self, graph: Dict[str, Set[str]]) -> List[Set[str]]:
        """Find connected components in transcript graph using BFS"""
        visited = set()
        components = []
        
        for transcript_id in graph.keys():
            if transcript_id not in visited:
                # BFS to find connected component
                component = set()
                queue = deque([transcript_id])
                
                while queue:
                    current = queue.popleft()
                    if current not in visited:
                        visited.add(current)
                        component.add(current)
                        
                        # Add neighbors to queue
                        for neighbor in graph[current]:
                            if neighbor not in visited:
                                queue.append(neighbor)
                
                components.append(component)

        return components
    
    def _build_multi_exon_interlap(self, multi_exon_loci: List[Set[str]], 
                                 multi_exon_merged: Dict) -> Tuple[Dict[str, InterLap], Dict[str, InterLap]]:
        """Build InterLap objects for efficient overlap detection"""
        gene_interlap_objects = {}
        exon_interlap_objects = {}
        
        # Add exon intervals for each locus
        for locus_idx, locus_transcripts in enumerate(multi_exon_loci):
            locus_id = f"locus_{locus_idx}"
            loci_start = []
            loci_end = []
            chrom_strand_key = (multi_exon_merged[next(iter(locus_transcripts))].chromosome, 
                                multi_exon_merged[next(iter(locus_transcripts))].strand)
            for transcript_id in locus_transcripts:
                transcript_info = multi_exon_merged[transcript_id]
                loci_start.append(transcript_info.start)
                loci_end.append(transcript_info.end)

                # Initialize InterLap for exon level if needed
                if locus_id not in exon_interlap_objects:
                    exon_interlap_objects[locus_id] = InterLap()
                
                # Add each exon as an interval
                for exon in transcript_info.exons:
                    exon_interlap_objects[locus_id].add((exon.start, exon.end, locus_id))

            # Initialize InterLap for gene level if needed
            if chrom_strand_key not in gene_interlap_objects:
                gene_interlap_objects[chrom_strand_key] = InterLap()

            # Add the entire locus as an interval
            gene_interlap_objects[chrom_strand_key].add((min(loci_start), max(loci_end), locus_id))

        return gene_interlap_objects, exon_interlap_objects
    
    def _assign_single_exon_to_loci_interlap(self, single_exon_merged: Dict,
                                            multi_exon_loci: List[Set[str]], 
                                            multi_exon_merged: Dict) -> Tuple[List[Set[str]], List]:
        """Add single-exon transcripts lying in an intron of an overlapping multi-exon locus to that locus.

        Single-exon transcripts overlapping an exon of an overlapping locus are dropped; the others are
        returned as orphans.
        """
        
        # Build InterLap objects for efficient overlap detection
        gene_interlap_objects, exon_interlap_objects = self._build_multi_exon_interlap(multi_exon_loci, multi_exon_merged)
        
        updated_loci = [locus.copy() for locus in multi_exon_loci]  # Copy existing loci
        orphan_single_exon = []
        
        for transcript_id, transcript_info in single_exon_merged.items():
            chrom_strand_key = (transcript_info.chromosome, transcript_info.strand)
            
            # Skip if no multi-exon transcripts on this chromosome-strand
            if chrom_strand_key not in gene_interlap_objects:
                orphan_single_exon.append(transcript_id)
                continue
            
            # Find overlapping intervals using InterLap
            single_start = transcript_info.start
            single_end = transcript_info.end
            
            overlapping_locus = list(gene_interlap_objects[chrom_strand_key].find((single_start, single_end)))

            if not overlapping_locus:
                orphan_single_exon.append(transcript_id)
                continue
            
            # Drop it if it overlaps an exon of an overlapping locus; otherwise join the first overlapping locus
            overlaps_exon = False
            for _, _, locus_id in overlapping_locus:
                overlapping_exon = list(exon_interlap_objects[locus_id].find((single_start, single_end)))
                if overlapping_exon:
                    overlaps_exon = True
                    break
            if not overlaps_exon:
                locus_id = overlapping_locus[0][2]  # Take the first overlapping locus
                locus_idx = int(locus_id.split('_')[1])
                updated_loci[locus_idx].add(transcript_id)
                
        return updated_loci, orphan_single_exon
    
    def _group_orphan_single_exon(self, orphan_single_exon: List, 
                                         single_exon_merged: Dict) -> Tuple[Dict[Tuple[str, str], List[str]], Dict[Tuple[str, str], InterLap]]:
        """
        Group orphan single-exon transcripts by chromosome and strand,
        then sort by start site (ascending) and length (descending)
        
        Args:
            orphan_single_exon: List of orphan single-exon transcript IDs
            single_exon_merged: Dictionary of transcript_id -> MergedTranscriptInfo
            
        Returns:
            Tuple of (dict mapping (chromosome, strand) to transcript IDs,
            dict mapping (chromosome, strand) to an InterLap of those transcripts)
        """
        # Group by chromosome and strand
        grouped_orphans = defaultdict(list)
        orphan_interlap = defaultdict(InterLap)
        
        for transcript_id in orphan_single_exon:
            transcript_info = single_exon_merged[transcript_id]
            chrom_strand_key = (transcript_info.chromosome, transcript_info.strand)
            grouped_orphans[chrom_strand_key].append(transcript_id)

            # Add to InterLap for overlap detection
            orphan_interlap[chrom_strand_key].add((transcript_info.start, transcript_info.end, transcript_id))

        return dict(grouped_orphans), orphan_interlap

    def _create_orphan_loci(self, orphan_single_exon: List, 
                           single_exon_merged: Dict) -> List[List[str]]:
        """Create loci from groups of overlapping orphan single-exon transcripts"""
        orphan_loci = []
        
        # Group orphan single-exon transcripts by chromosome and strand
        grouped_orphans, orphan_interlap = self._group_orphan_single_exon(orphan_single_exon, single_exon_merged)

        # Process each chromosome-strand group
        for (chrom, strand), sorted_transcripts in grouped_orphans.items():
            remaining_orphans = set(sorted_transcripts)
            
            while remaining_orphans:
                current_orphan = remaining_orphans.pop()
                current_locus = [current_orphan]
                
                # BFS to find all connected orphan transcripts
                to_check = [current_orphan]
                while to_check:
                    checking = to_check.pop()
                    checking_info = single_exon_merged[checking]
                    
                    # Find overlapping orphans using InterLap
                    overlaps = list(orphan_interlap[(chrom, strand)].find((checking_info.start, checking_info.end)))
                    
                    for overlap_start, overlap_end, overlapping_id in overlaps:
                        if overlapping_id in remaining_orphans:
                            current_locus.append(overlapping_id)
                            to_check.append(overlapping_id)
                            remaining_orphans.remove(overlapping_id)

                orphan_loci.append(current_locus)

        return orphan_loci

    def _natural_chromosome_sort_key(self, chromosome: str) -> Tuple:
        """Sort key: numbered chromosomes in numeric order, then X, Y, mitochondrial, scaffolds and other contigs."""
        # Store original for final comparison
        original = chromosome
        
        # Remove a chr/Chr/CHR prefix
        cleaned = re.sub(r'^(chr|Chr|CHR)', '', chromosome)
        
        # Numbered chromosomes
        num_match = re.match(r'^(\d+)([._].*)?$', cleaned)
        if num_match:
            # Return: (priority=0, number, suffix, original)
            number = int(num_match.group(1))
            suffix = num_match.group(2) or ''
            return (0, number, suffix, original)
        
        # Check for sex chromosomes
        if re.match(r'^X([._].*)?$', cleaned, re.IGNORECASE):
            suffix = re.sub(r'^X', '', cleaned, flags=re.IGNORECASE)
            return (1, 0, suffix, original)  # X comes before Y
        
        if re.match(r'^Y([._].*)?$', cleaned, re.IGNORECASE):
            suffix = re.sub(r'^Y', '', cleaned, flags=re.IGNORECASE)
            return (1, 1, suffix, original)  # Y comes after X
        
        # Check for mitochondrial
        if re.match(r'^M(T)?([._].*)?$', cleaned, re.IGNORECASE):
            suffix = re.sub(r'^M(T)?', '', cleaned, flags=re.IGNORECASE)
            return (2, 0, suffix, original)
        
        # Check for known scaffold patterns (NCBI style)
        # Examples: KI270706.1, GL000008.2, KN196487.1
        scaffold_match = re.match(r'^([A-Z]{2})(\d+)\.(\d+)$', cleaned)
        if scaffold_match:
            prefix = scaffold_match.group(1)
            number = int(scaffold_match.group(2))
            version = int(scaffold_match.group(3))
            return (3, prefix, number, version, original)
        
        # Check for RefSeq accessions
        # Examples: NC_000001.11, NW_003315952.1, NT_187661.1
        refseq_match = re.match(r'^(N[CGTW])_(\d+)\.(\d+)$', cleaned)
        if refseq_match:
            prefix = refseq_match.group(1)
            number = int(refseq_match.group(2))
            version = int(refseq_match.group(3))
            # NC (complete) < NG (genomic) < NT (contig) < NW (WGS)
            prefix_order = {'NC': 0, 'NG': 1, 'NT': 2, 'NW': 3}
            return (4, prefix_order.get(prefix, 4), number, version, original)
        
        # Check for contig patterns
        contig_match = re.match(r'^(contig|ctg|scaffold|scaf)[\s_-]?(\d+)', cleaned, re.IGNORECASE)
        if contig_match:
            number = int(contig_match.group(2))
            return (5, number, original)
        
        # For anything else, try to extract numbers for natural sorting
        # Split into alternating string/number parts
        parts = []
        for part in re.split(r'(\d+)', cleaned):
            if part.isdigit():
                parts.append((0, int(part)))  # Numbers sort before strings
            elif part:
                parts.append((1, part.lower()))  # Case-insensitive string comparison
        
        if not parts:
            parts = [(1, cleaned.lower())]
        
        return (6, tuple(parts), original)


    def _sort_loci_by_genomic_position(self, all_loci: List[Set[str]], 
                                     multi_exon_merged: Dict, 
                                     single_exon_merged: Dict) -> List[Set[str]]:
        """
        Sort loci by chromosome and average start position for consistent ordering
        
        Args:
            all_loci: List of loci (sets of transcript IDs)
            multi_exon_merged: Dictionary of multi-exon transcripts
            single_exon_merged: Dictionary of single-exon transcripts
            
        Returns:
            Sorted list of loci
        """
        # Create list of (chrom_key, avg_start, locus) tuples for sorting
        locus_data = []
        
        for locus_transcripts in all_loci:
            if not locus_transcripts:
                continue
                
            # Get chromosome and start positions for all transcripts in this locus
            chromosomes = []
            start_positions = []
            
            for transcript_id in locus_transcripts:
                if transcript_id in multi_exon_merged:
                    transcript_info = multi_exon_merged[transcript_id]
                    chromosomes.append(transcript_info.chromosome)
                    start_positions.append(transcript_info.start)
                elif transcript_id in single_exon_merged:
                    transcript_info = single_exon_merged[transcript_id]
                    chromosomes.append(transcript_info.chromosome)
                    start_positions.append(transcript_info.start)
            
            if not chromosomes or not start_positions:
                continue
                
            # Use the most common chromosome (should be the same for all transcripts in a locus)
            chromosome = max(set(chromosomes), key=chromosomes.count)

            # Calculate average start position
            avg_start = sum(start_positions) / len(start_positions)
            
            # Use consistent natural sorting for chromosome names
            # This handles: chr1, chr2, chrX, chrY, chrM, KI270706.1, NC_000001.11, etc.
            chrom_key = self._natural_chromosome_sort_key(chromosome)
            
            locus_data.append((chrom_key, avg_start, locus_transcripts))
        
        # Sort by chromosome (natural sort), then by average start position
        locus_data.sort(key=lambda x: (x[0], x[1]))

        # Return sorted loci
        return [locus[2] for locus in locus_data]
    
    def _sort_transcripts_in_locus(self, locus_transcripts: Set[str], 
                                 multi_exon_merged: Dict, 
                                 single_exon_merged: Dict) -> List[str]:
        """
        Sort transcripts within a locus by start and end position
        
        Args:
            locus_transcripts: Set of transcript IDs in the locus
            multi_exon_merged: Dictionary of multi-exon transcripts
            single_exon_merged: Dictionary of single-exon transcripts
            
        Returns:
            Sorted list of transcript IDs
        """
        transcript_data = []
        
        for transcript_id in locus_transcripts:
            if transcript_id in multi_exon_merged:
                transcript_info = multi_exon_merged[transcript_id]
                # Sort by start, end, exon count, mean exon start and end
                average_exon_start = sum(exon.start for exon in transcript_info.exons) / transcript_info.exon_count
                average_exon_end = sum(exon.end for exon in transcript_info.exons) / transcript_info.exon_count
                transcript_data.append((transcript_info.start, transcript_info.end, len(transcript_info.exons), average_exon_start, average_exon_end, transcript_id))

            elif transcript_id in single_exon_merged:
                transcript_info = single_exon_merged[transcript_id]
                transcript_data.append((transcript_info.start, transcript_info.end, 1, transcript_info.start, transcript_info.end, transcript_id))

        # Sort by start position
        transcript_data.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
        return [item[5] for item in transcript_data]

    def group_transcripts_by_loci(self, multi_exon_merged: Dict, 
                                 single_exon_merged: Dict) -> Tuple[Dict, Dict, Dict]:
        """
        Group transcripts into genomic loci and rename transcript IDs
        
        Args:
            multi_exon_merged: Dictionary of transcript_id -> MergedTranscriptInfo (multi-exon only)
            single_exon_merged: Dictionary of transcript_id -> MergedTranscriptInfo (single-exon only)
            
        Returns:
            Tuple of (renamed_single_exon, renamed_multi_exon, locus_info) dictionaries
            
        Note:
            Uses self.output_dir for cache location and self.resume to control cache loading
        """
        
        # Handle resume mode
        if self.resume:

            # Check if pickle file exists and is valid
            if check_pickle_md5(str(self.transcript_info)):
                try:
                    logger.info("Found valid cached grouping results (MD5 verified), loading...")
                    cached_data = load_pickle(str(self.transcript_info))
                    renamed_single_exon = cached_data['single_exon_transcripts']
                    renamed_multi_exon = cached_data['multi_exon_transcripts']
                    locus_info = cached_data['locus_info']
                    logger.info("Successfully loaded cached grouping results")
                    return renamed_single_exon, renamed_multi_exon, locus_info
                except Exception as e:
                    logger.warning(f"Failed to load cache: {e}")
            else:
                logger.info("transcript_info.pkl: MD5 mismatch or file missing")
        
        if not multi_exon_merged and not single_exon_merged:
            raise ValueError("No transcripts provided for grouping.")
        
        logger.info("Starting transcript loci grouping...")

        # Step 1: Group multi-exon transcripts by shared splice sites (donors/acceptors)
        logger.info("Building splice site-based graph for multi-exon transcripts...")
        transcript_graph = self._build_splice_site_graph(multi_exon_merged)
        
        # Find connected components (loci)
        logger.info("Finding connected components...")
        multi_exon_loci = self._find_connected_components(transcript_graph)
        
        logger.info(f"Found {len(multi_exon_loci)} multi-exon loci")
        logger.info(f"Found {len(single_exon_merged)} single-exon transcripts")
        
        # Step 2: Assign single-exon transcripts to existing loci using InterLap
        updated_loci, orphan_single_exon = self._assign_single_exon_to_loci_interlap(
            single_exon_merged, multi_exon_loci, multi_exon_merged
        )
        
        overlap_count = len(single_exon_merged) - len(orphan_single_exon)
        logger.info(f"{overlap_count} single-exon transcripts overlap multi-exon loci "
                    "(intronic ones join the locus, exonic ones are dropped)")
        logger.info(f"Found {len(orphan_single_exon)} orphan single-exon transcripts")
        
        # Step 3: Create loci for orphan single-exon transcripts
        logger.info("Creating loci for orphan single-exon transcripts...")
        orphan_loci = self._create_orphan_loci(orphan_single_exon, single_exon_merged)
        
        logger.info(f"Created {len(orphan_loci)} orphan single-exon loci")
        
        # Step 4: Combine all loci and sort by genomic position
        all_loci = updated_loci + orphan_loci
        
        # Sort loci by chromosome and average start position for consistent ordering
        logger.info("Sorting loci by genomic position...")
        sorted_loci = self._sort_loci_by_genomic_position(all_loci, multi_exon_merged, single_exon_merged)
        
        # Create renamed versions of multi_exon_merged and single_exon_merged
        # collect loci info
        renamed_multi_exon = {}
        renamed_single_exon = {}
        locus_info = defaultdict(list)
        
        for locus_idx, locus_transcripts in enumerate(sorted_loci):
            locus_id = f"{self.prefix}.{locus_idx + 1}"
            
            # Sort transcripts within this locus by start position

            sorted_transcripts = self._sort_transcripts_in_locus(
                locus_transcripts, multi_exon_merged, single_exon_merged
            )

            # Process transcripts in this locus
            transcript_counter = 1
            for transcript_id in sorted_transcripts:
                new_transcript_id = f"{locus_id}.{transcript_counter}"
                locus_info[locus_id].append(new_transcript_id)
                transcript_counter += 1
                
                # Add to appropriate renamed dictionary
                if transcript_id in multi_exon_merged:
                    renamed_multi_exon[new_transcript_id] = multi_exon_merged[transcript_id]
                    renamed_multi_exon[new_transcript_id].transcript_id = new_transcript_id
                elif transcript_id in single_exon_merged:
                    renamed_single_exon[new_transcript_id] = single_exon_merged[transcript_id]
                    renamed_single_exon[new_transcript_id].transcript_id = new_transcript_id
        
        # Save to cache
        try:
            logger.info("Saving grouping results to cache...")
            save_pickle({
                'single_exon_transcripts': renamed_single_exon,
                'multi_exon_transcripts': renamed_multi_exon,
                'locus_info': locus_info
            }, str(self.transcript_info))
            logger.info("Saved grouping results to cache with MD5 checksums")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")

        return renamed_single_exon, renamed_multi_exon, locus_info

    def write_collapsed_gtf(self, renamed_multi_exon: Dict, 
                           renamed_single_exon: Dict):
        """Write grouped transcripts to GTF format.
        
        Args:
            renamed_multi_exon: Dictionary of renamed multi-exon transcripts
            renamed_single_exon: Dictionary of renamed single-exon transcripts
        """
        with open(self.collapsed_gtf, 'w') as f:
            # Process multi-exon transcripts
            for transcript_id, transcript_info in renamed_multi_exon.items():
                # Write transcript entry
                f.write(format_gtf_line(create_gtf_transcript_entry(
                    transcript_id, transcript_info, "LAMP_grouping"
                )))
                
                # Write exon entries
                sorted_exons = sorted(transcript_info.exons, key=lambda x: x.start)
                for exon_number, exon in enumerate(sorted_exons, 1):
                    f.write(format_gtf_line(create_gtf_exon_entry(
                        transcript_id, transcript_info, exon, exon_number, "LAMP_grouping"
                    )))
            
            # Process single-exon transcripts
            for transcript_id, transcript_info in renamed_single_exon.items():
                # Write transcript entry
                f.write(format_gtf_line(create_gtf_transcript_entry(
                    transcript_id, transcript_info, "LAMP_grouping"
                )))
                
                # Write single exon entry (use transcript coordinates)
                exon = ExonInfo(transcript_info.start, transcript_info.end)
                f.write(format_gtf_line(create_gtf_exon_entry(
                    transcript_id, transcript_info, exon, 1, "LAMP_grouping"
                )))

def group_wrapper(multi_exon_merged: Dict, single_exon_merged: Dict, output_dir: str, 
                  label: str = 'LAMP', resume: bool = False) -> Tuple[Dict, Dict, Dict]:
    """
    Convenience function to group transcripts by loci and rename transcript IDs
    
    Args:
        multi_exon_merged: Dictionary of transcript_id -> MergedTranscriptInfo (multi-exon only)
        single_exon_merged: Dictionary of transcript_id -> MergedTranscriptInfo (single-exon only)
        output_dir: Output directory for GTF file and cached results
        label: Prefix for locus IDs
        resume: If True, load cached results if available and valid
        
    Returns:
        Tuple of (renamed_single_exon, renamed_multi_exon, locus_info) dictionaries
    """
    grouper = TranscriptLociGrouper(label, output_dir=output_dir, resume=resume)
    renamed_single_exon, renamed_multi_exon, locus_info = grouper.group_transcripts_by_loci(
        multi_exon_merged, single_exon_merged)
    grouper.write_collapsed_gtf(renamed_multi_exon, renamed_single_exon)

    return renamed_single_exon, renamed_multi_exon, locus_info
