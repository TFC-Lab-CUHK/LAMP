"""
GTF line parsing utilities
"""

import logging
import re
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# key "value" or key value, separated by ';' (a quoted value may contain ';')
_ATTRIBUTE = re.compile(r'(?:^|;)\s*([^\s";]+)\s+(?:"([^"]*)"|([^;]*?))\s*(?=;|$)')

class GTFLineParser:
    """Parser for individual GTF lines"""
    
    def __init__(self):
        self.valid_strands = {'+', '-'}
        self.target_features = {'transcript', 'mRNA', 'exon'}
    
    def parse_line(self, line: str, line_num: int = 0) -> Optional[Dict]:
        """
        Parse a single GTF line
        
        Args:
            line: GTF line string
            line_num: Line number for error reporting
            
        Returns:
            Dictionary with parsed fields or None if invalid
        """
        # Skip comments and empty lines
        if line.startswith('#') or not line.strip():
            return None
        
        fields = line.split('\t')
        if len(fields) != 9:
            logger.debug(f"Line {line_num}: Expected 9 fields, got {len(fields)}")
            return None
        
        try:
            # Parse and validate numeric fields
            start = int(fields[3])
            end = int(fields[4])
            
            if start > end:
                logger.warning(f"Line {line_num}: Invalid coordinates start ({start}) > end ({end})")
                return None
            
            strand = fields[6]  # '.'/'?' kept: transcripts without a strand are counted and skipped later

            # Parse attributes
            attributes = self.parse_attributes(fields[8], line_num)
            
            return {
                'seqname': fields[0].strip(),
                'source': fields[1].strip(),
                'feature': fields[2].strip(),
                'start': start,
                'end': end,
                'score': fields[5].strip() if fields[5] != '.' else None,
                'strand': strand,
                'frame': fields[7].strip() if fields[7] != '.' else None,
                'attributes': attributes
            }
            
        except (ValueError, IndexError) as e:
            logger.debug(f"Line {line_num}: Error parsing GTF line: {e}")
            return None
    
    def parse_attributes(self, attr_string: str, line_num: int = 0) -> Dict[str, str]:
        """
        Parse GTF attributes column
        
        Args:
            attr_string: Attributes string from GTF
            line_num: Line number for error reporting
            
        Returns:
            Dictionary of attribute key-value pairs
        """
        attributes = {}
        for match in _ATTRIBUTE.finditer(attr_string.strip()):
            key, quoted, bare = match.groups()
            attributes[key] = quoted if quoted is not None else bare.strip('"')
        return attributes

    def is_target_feature(self, feature: str) -> bool:
        """Check if feature is one we're interested in"""
        return feature in self.target_features
