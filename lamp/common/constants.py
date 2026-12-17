"""Shared constants for the LAMP pipeline."""

# Read alignment features
DEFAULT_LARGE_INDEL_THRESHOLD = 50  # bp; internal indels at least this long count as large

# Post-filtering
DEFAULT_ESCAPE_SCORE = 1.0          # score at or above which a transcript skips post-filtering
DEFAULT_TSS_DISTANCE = 100          # bp distance from fragment TSS to parent TSS
EXON_BOUNDARY_TOLERANCE = 5         # bp tolerance for exon boundary matching

# Core promoter motifs scanned upstream of fragment TSSs (position relative to the TSS)
PROMOTER_MOTIFS = {
    'TATA_canonical': {
        'pattern': r'TATAAA',
        'position': (-35, -20),
        'description': 'Canonical TATA box'
    },
    'TATA_variant': {
        'pattern': r'TATA[AT]A[ATG]',
        'position': (-35, -20),
        'description': 'TATA box variant'
    },
    'CAAT_box': {
        'pattern': r'CCAAT',
        'position': (-90, -60),
        'description': 'CAAT box'
    },
    'GC_box': {
        'pattern': r'GGGCGG',
        'position': (-100, -40),
        'description': 'GC box (SP1 site)'
    },
    'Initiator': {
        'pattern': r'[CT][CT]A[ACGT][AT][CT][CT]',
        'position': (-5, 10),
        'description': 'Initiator element'
    },
    'DPE': {
        'pattern': r'[AG]G[AT][CT][AG]',
        'position': (25, 35),
        'description': 'DPE element'
    },
    'BREu': {
        'pattern': r'[GC][GC][AG]CGCC',
        'position': (-40, -25),
        'description': 'BRE upstream'
    },
    'BREd': {
        'pattern': r'[AG]T[GT][GT]GTG',
        'position': (-25, -15),
        'description': 'BRE downstream'
    }
}

# Promoter scanning window
DEFAULT_PROMOTER_UPSTREAM = 250     # bp upstream of TSS
DEFAULT_PROMOTER_DOWNSTREAM = 50    # bp downstream of TSS

# Sequencing platforms: minimap2 preset used by default for each bundled model (see model_io.PLATFORM_MODELS)
PLATFORM_PRESETS = {"ont-drna": "map-ont", "ont-cdna": "map-ont", "pacbio": "map-hifi"}
DEFAULT_PLATFORM = "ont-drna"

# Logging
LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'
