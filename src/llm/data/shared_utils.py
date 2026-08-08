"""
Shared utility functions for metabolite data generation.

Common text processing, ID handling, and name extraction functions used across:
- cpt/create_cpt_data.py (continued pretraining)
- instruct/utils.py (instruction tuning)
"""

import re
import random

import numpy as np


# =============================================================================
# Text Cleaning - Probabilistic Boilerplate Handling
# =============================================================================

# Boilerplate preservation rate (applied per boilerplate type)
PRESERVE_RATE = 0.01          # 1% keep full boilerplate
MIN_PRESERVE_COUNT = 50       # Minimum samples to preserve
MAX_PRESERVE_COUNT = 500      # Maximum samples to preserve
# Remaining 99% → remove boilerplate entirely


# ============================================
# BOILERPLATE TRACKER
# ============================================

class BoilerplateTracker:
    """
    Tracks boilerplate counts across dataset and decides which samples to preserve.
    
    Implements two-pass strategy:
    - Pass 1 (count): Count total samples containing each boilerplate type
    - Pass 2 (process): Preserve 1% (min 50, max 500) per type, remove rest
    
    Usage:
        # Pass 1: Count
        tracker = BoilerplateTracker()
        for sample in dataset:
            clean_boilerplate(sample['text'], tracker=tracker)
        tracker.finalize_counts()
        
        # Pass 2: Process
        for sample in dataset:
            sample['text'] = clean_boilerplate(sample['text'], tracker=tracker)
    """
    
    def __init__(self):
        self.total_counts = {}       # Total samples with each boilerplate type
        self.preserve_targets = {}   # How many to preserve (calculated after count phase)
        self.preserved_counts = {}   # How many we've preserved so far
        self.phase = 'count'         # 'count' or 'process'
        
    def count(self, boilerplate_type: str):
        """Count phase: increment total for this boilerplate type."""
        if boilerplate_type not in self.total_counts:
            self.total_counts[boilerplate_type] = 0
        self.total_counts[boilerplate_type] += 1
        
    def finalize_counts(self):
        """
        After counting phase, calculate preserve targets for each type.
        
        Formula: 1% of total, with bounds [50, 500]
        """
        self.phase = 'process'
        for btype, total in self.total_counts.items():
            preserve_count = int(total * PRESERVE_RATE)
            preserve_count = max(preserve_count, MIN_PRESERVE_COUNT)
            preserve_count = min(preserve_count, MAX_PRESERVE_COUNT)
            # Don't preserve more than total available
            preserve_count = min(preserve_count, total)
            self.preserve_targets[btype] = preserve_count
            self.preserved_counts[btype] = 0
            
    def should_preserve(self, boilerplate_type: str) -> bool:
        """
        Process phase: decide if this sample should be preserved.
        
        Uses reservoir sampling approach for uniform random selection.
        """
        if self.phase == 'count':
            # During count phase, just count
            self.count(boilerplate_type)
            return True  # Return True to skip processing during count
            
        # During process phase, decide whether to preserve
        if boilerplate_type not in self.preserve_targets:
            # No target set (shouldn't happen), default to remove
            return False
            
        target = self.preserve_targets[boilerplate_type]
        preserved = self.preserved_counts[boilerplate_type]
        
        if preserved >= target:
            # Already preserved enough
            return False
            
        # Reservoir sampling: probability = (target - preserved) / (total - current_position)
        # For simplicity, use: if we haven't hit target yet, randomly decide
        import random
        remaining_needed = target - preserved
        # Calculate approximate probability
        total = self.total_counts[boilerplate_type]
        prob = remaining_needed / (total - preserved + 1)
        
        if random.random() < prob:
            self.preserved_counts[boilerplate_type] += 1
            return True
        
        return False


# ============================================
# PROBLEM 1: Boilerplate Removal Functions
# ============================================

# Helper function for start/end pattern matching
def handle_boilerplate_section(text: str, start_pattern: str, end_pattern: str, 
                               boilerplate_type: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle boilerplate section by finding start and end points.
    
    Args:
        text: The text to process
        start_pattern: Regex pattern marking boilerplate start
        end_pattern: Regex pattern marking boilerplate end (use "" if goes to end of text)
        boilerplate_type: Type identifier for tracking (e.g., 'cardiolipin', 'oxidized_lipid')
        tracker: BoilerplateTracker instance for two-pass processing (None = remove all)
    
    Returns:
        Processed text with boilerplate preserved or removed
    """
    # Find start of boilerplate
    start_match = re.search(start_pattern, text, re.IGNORECASE)
    if not start_match:
        return text
    
    # Decide whether to preserve or remove
    if tracker is None:
        # No tracker: default to remove all boilerplate
        should_preserve = False
    else:
        should_preserve = tracker.should_preserve(boilerplate_type)
        if tracker.phase == 'count':
            # During count phase, return original text unchanged
            return text
    
    if should_preserve:
        # Preserve: keep original text
        return text
    
    # Remove: extract and reconstruct without boilerplate
    # Find end of boilerplate
    if end_pattern:
        # Search for end pattern after the start position
        remaining_text = text[start_match.end():]
        end_match = re.search(end_pattern, remaining_text, re.IGNORECASE)
        if end_match:
            # Calculate absolute position in original text
            end_pos = start_match.end() + end_match.end()
        else:
            # Fallback: if no end found, assume boilerplate goes to end of text
            end_pos = len(text)
    else:
        # No end pattern provided, assume boilerplate goes to end of text
        end_pos = len(text)
    
    # Extract sections
    text_before = text[:start_match.start()].rstrip()
    text_after = text[end_pos:].lstrip()
    
    # Reconstruct text without boilerplate
    if text_before and text_after:
        return text_before + " " + text_after
    elif text_before:
        return text_before
    elif text_after:
        return text_after
    else:
        return ""


def remove_cardiolipin_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle cardiolipin biosynthesis boilerplate.

    Detects boilerplate starting with:
    - "Cardiolipins are sometimes called a 'double' phospholipid"
    """
    start_pattern = r"Cardiolipins are sometimes called a 'double' phospholipid"
    end_pattern = r"and a representative molecule is chosen from each variation."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'cardiolipin', tracker
    )


def remove_oxidized_lipid_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle oxidized lipid biosynthesis boilerplate.

    Detects boilerplate starting with:
    - "The biosynthesis of oxidized lipids is mediated by several enzymatic families"
    """
    start_pattern = r"The biosynthesis of oxidized lipids is mediated by several enzymatic families"
    end_pattern = r"backbone, mainly through the action of LOX"
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'oxidized_lipid', tracker
    )


def remove_phospholipid_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle generic phospholipid boilerplate.

    Detects boilerplate starting with:
    - "Phospholipids are ubiquitous in nature and are key components"
    """
    start_pattern = r"Phospholipids are ubiquitous in nature and are key components"
    end_pattern = r"backbone, mainly through the action of LOX"
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'phospholipid', tracker
    )


def remove_triglyceride_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle triglyceride boilerplate.

    Detects boilerplate starting with:
    - "Triglycerides (TGs or TAGs) are also known as triacylglycerols"
    """
    start_pattern = r"Triglycerides \(TGs or TAGs\) are also known as triacylglycerols"
    end_pattern = r"serve as substrates for the synthesis of 1,2-diacylglycerols."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'triglyceride', tracker
    )


def remove_oxidized_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle oxidized phospholipids boilerplate (combined for PA, PC, PG, PE, PS, CDPDG).

    Detects boilerplate starting with:
    - "As is the case with diacylglycerols, [lipid type] can have many"
    """
    start_pattern = r"As is the case with diacylglycerols,"
    end_pattern = r"backbone, mainly through the action of LOX"
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'oxidized', tracker
    )

def remove_pi_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle phosphatidylinositol boilerplate.

    Detects boilerplate starting with:
    - "Phosphatidylinositols are important lipids, both as a key membrane"
    """
    start_pattern = r"Phosphatidylinositols are important lipids, both as a key membrane"
    end_pattern = r"1,2-diacylglycerol condensation with myo-inositol."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'pi', tracker
    )


def remove_pip_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle phosphatidylinositol phosphate boilerplate.

    Detects boilerplate starting with:
    - "Phosphatidylinositol phosphates are acidic (anionic) phospholipids"
    """
    start_pattern = r"As other PIPs, oxidized"
    end_pattern = r"of the concentration of phosphatidylinositol."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'pip', tracker
    )


def remove_acylcarnitine_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle acylcarnitine boilerplate.

    Detects boilerplate starting with:
    - "Acylcarnitines were first discovered more than 70 year ago"
    """
    start_pattern = r"Acylcarnitines were first discovered more than 70 year ago"
    end_pattern = r"acyl groups with more than 22 carbons."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'acylcarnitine', tracker
    )


def remove_acylcoa_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle acyl-CoA boilerplate.

    Detects boilerplate starting with:
    - "Coenzyme A was discovered in 1946 by Fritz Lipmann"
    """
    start_pattern = r"Coenzyme A was discovered in 1946 by Fritz Lipmann"
    end_pattern = r"health and disease will be uncovered for these molecules."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'acylcoa', tracker
    )


def remove_dipeptide_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle dipeptide boilerplate.

    Detects boilerplate starting with:
    - "It is an incomplete breakdown product of protein digestion"
    """
    start_pattern = r"It is an incomplete breakdown product of protein digestion"
    end_pattern = r"degradation pathways following further proteolysis."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'dipeptide', tracker
    )


def remove_cdpdg_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle CDP-diacylglycerol (non-oxidized) boilerplate.

    Detects boilerplate starting with:
    - "CDP-diacylglycerol is an important branchpoint intermediate"
    """
    start_pattern = r"CDP-diacylglycerol is an important branchpoint intermediate"
    end_pattern = r"or so of the total phospholipids\)."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'cdpdg', tracker
    )


def remove_nacylamide_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Handle N-acylamide boilerplate.

    Detects boilerplate containing:
    - "N-acylamides can be classified into 9 different categories"
    """
    start_pattern = r"N-acylamides can be classified into 9 different categories"
    end_pattern = r"health and disease will be uncovered for these molecules."
    
    return handle_boilerplate_section(
        text, start_pattern, end_pattern, 'nacylamide', tracker
    )


def clean_boilerplate(text: str, tracker: 'BoilerplateTracker' = None) -> str:
    """
    Master function: apply all boilerplate handling with preservation tracking.
    
    Args:
        text: Text to clean
        tracker: BoilerplateTracker for two-pass processing (None = remove all)
    
    Usage:
        # Pass 1: Count
        tracker = BoilerplateTracker()
        for sample in dataset:
            clean_boilerplate(sample['text'], tracker=tracker)
        tracker.finalize_counts()
        
        # Pass 2: Process  
        for sample in dataset:
            sample['text'] = clean_boilerplate(sample['text'], tracker=tracker)
    """
    text = remove_cardiolipin_boilerplate(text, tracker)
    text = remove_oxidized_lipid_boilerplate(text, tracker)
    text = remove_phospholipid_boilerplate(text, tracker)
    text = remove_triglyceride_boilerplate(text, tracker)
    text = remove_oxidized_boilerplate(text, tracker)
    text = remove_pi_boilerplate(text, tracker)
    text = remove_pip_boilerplate(text, tracker)
    text = remove_acylcarnitine_boilerplate(text, tracker)
    text = remove_acylcoa_boilerplate(text, tracker)
    text = remove_dipeptide_boilerplate(text, tracker)
    text = remove_cdpdg_boilerplate(text, tracker)
    text = remove_nacylamide_boilerplate(text, tracker)
    return text


# ============================================
# PROBLEM 2: Reference Identifier Removal
# ============================================

def remove_pmid_references(text: str) -> str:
    """
    Remove PMID citations in all formats.

    Handles:
    - (PMID:12345) or (PMID: 12345)
    - (PMID: 12345, 67890, 99999) - multiple comma-separated PMIDs
    - PMID:12345 or PMID 12345
    - [PMID:12345]
    - [PMID: 12345, 67890] - multiple comma-separated PMIDs in brackets
    """
    patterns = [
        r'\s*\(PMID[:\s]*\d+(?:,\s*\d+)*\)\.?',      # (PMID:12345) or (PMID: 12345, 67890, 99999)
        r'\s*\[PMID[:\s]*\d+(?:,\s*\d+)*\]',          # [PMID:12345] or [PMID: 12345, 67890]
        r'\s*PMID[:\s]+\d+(?:,\s*\d+)*\.?',           # PMID: 12345 or PMID 12345, 67890
    ]

    for pattern in patterns:
        text = re.sub(pattern, '', text)

    return text


def remove_ec_references(text: str) -> str:
    """
    Remove EC number references but preserve enzyme/reaction names.

    Handles:
    - (cf. EC 1.2.3.4, enzyme name) → enzyme name
    - (cf. EC 1.2.3.4) → removed
    - (EC 1.1.1.170) → removed
    - [see EC 1.2.3.4 hexokinase] → hexokinase
    - cf. EC 1.2.3.4. → removed
    """
    # Pattern 1: (cf. EC X.X.X.X, name) → extract name after comma
    text = re.sub(
        r'\(cf\.\s*EC\s*[\d\.]+\s*,\s*([^)]+)\)',
        r'\1',
        text,
        flags=re.IGNORECASE
    )
    
    # Pattern 2: [see EC X.X.X.X name] → extract name after EC number
    text = re.sub(
        r'\[see\s+EC\s*[\d\.]+\s+([^\]]+)\]',
        r'\1',
        text,
        flags=re.IGNORECASE
    )
    
    # Pattern 3: (EC X.X.X.X) without cf./see → remove entirely
    text = re.sub(
        r'\s*\(EC\s*[\d\.]+\)',
        '',
        text,
        flags=re.IGNORECASE
    )
    
    # Pattern 4: (cf. EC X.X.X.X) without name → remove entirely
    text = re.sub(
        r'\s*\(cf\.\s*EC\s*[\d\.]+\)',
        '',
        text,
        flags=re.IGNORECASE
    )
    
    # Pattern 5: cf. EC X.X.X.X. standalone → remove entirely
    text = re.sub(
        r'\s*cf\.\s*EC\s*[\d\.]+\.?',
        '',
        text,
        flags=re.IGNORECASE
    )

    return text


def remove_md_references(text: str) -> str:
    """
    Remove [MD:xxx] KEGG module references.

    Handles: [MD:M00021], [MD:M00338], etc.
    """
    pattern = r'\s*\[MD:[^\]]+\]'
    text = re.sub(pattern, '', text)
    return text


def remove_urls(text: str) -> str:
    """
    Remove URLs and email addresses in brackets or parentheses.

    Handles:
    - URLs in brackets: [www.example.com], [http://example.com], [https://example.com]
    - URLs in parentheses: (www.example.com), (http://example.com), (wikipedia)
    - Email addresses: [user@example.com], (user@example.com)
    - URLs without protocol: [example.com/path]
    - Malformed URLs with spaces: http://www. non-benzodiazepines. org. uk/equivalents.
    """
    patterns = [
        # Malformed URLs with spaces between dots (e.g., http://www. example. com)
        r'\s*https?://\s*www\.\s*[a-zA-Z0-9\s\-\.]+\s*\.\s*[a-zA-Z]{2,}[^\s\[\]\(\)]*',
        # URLs with protocol in brackets/parentheses
        r'\s*[\[\(]https?://[^\]\)]+[\]\)]',
        # www URLs in brackets/parentheses
        r'\s*[\[\(]www\.[^\]\)]+[\]\)]',
        # Email addresses in brackets/parentheses
        r'\s*[\[\(][^\s\[\]\(\)]+@[^\s\[\]\(\)]+[\]\)]',
        # Generic domain-like patterns in brackets (e.g., example.com/path)
        r'\s*[\[\(][a-zA-Z0-9-]+\.[a-zA-Z]{2,}[^\s\[\]\(\)]*[\]\)]',
        # Standalone website names in parentheses (e.g., (wikipedia), (pubmed))
        r'\s*\([a-zA-Z]+\s*\.\s*(?:com|org|net|edu|gov|uk|de|fr|jp)\)',
        r'\s*\((?:wikipedia|pubmed|ncbi|kegg|hmdb|chembl|drugbank)\)',
    ]
    
    for pattern in patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    
    return text


def remove_bracket_citations(text: str) -> str:
    """
    Remove inline citations in brackets.

    Handles:
    - Single: [1], [2]
    - Multiple: [1, 2], [1,2], [1, 2, 3]
    - Ranges: [1-2], [1–2] (en-dash), [1−2] (minus), [1‐2] (non-breaking hyphen)
    - Mixed: [1-3, 5, 7-9]
    """
    # Pattern matches brackets containing only digits, spaces, commas, and various dash types
    pattern = r'\s*\[\d+(?:[\s,\-–−‐]+\d+)*\]'
    text = re.sub(pattern, '', text)
    return text


def remove_leftover_reference_fragments(text: str) -> str:
    """
    Remove leftover reference fragments after main reference removal.

    Sometimes reference removal leaves behind partial brackets like "[CCD"
    or other abbreviated references that should be cleaned up.

    Examples:
        - "ingredient. [CCD Additionally" -> "ingredient. Additionally"
        - "flavour. [XXX It is" -> "flavour. It is"
    """
    # Remove standalone brackets with abbreviations before sentence connectors
    text = re.sub(r'\.\s*\[CCD\s+(?=Additionally|According|It)', '. ', text)
    text = re.sub(r'\s+\[CCD\s+', ' ', text)

    # More general: remove any leftover "[XXX" pattern (2-5 uppercase letters)
    text = re.sub(r'\.\s*\[\w{2,5}\s+(?=Additionally|According|It)', '. ', text)

    return text


def clean_references(text: str) -> str:
    """
    Master function: apply all reference removals.
    """
    text = remove_pmid_references(text)
    text = remove_ec_references(text)
    text = remove_md_references(text)
    text = remove_bracket_citations(text)
    text = remove_urls(text)
    text = remove_leftover_reference_fragments(text)

    return text


# ============================================
# HTML Tag Removal
# ============================================

def strip_html_tags(text: str) -> str:
    """
    Strip HTML tags and entities from text.

    Handles:
    - Standard tags: <br>, <sub>, <sup>, <i>, <b>, <p>, <ht>, <systematic_name>
    - Self-closing tags: <br />, <br/>
    - HTML entities: &amp; &lt; &gt; &quot; &nbsp;
    - Numeric entities: &#946; &#8594; etc.
    """
    # Replace <br> variants with space
    text = re.sub(r'<br\s*/?>', ' ', text, flags=re.IGNORECASE)

    # Remove all remaining HTML tags
    text = re.sub(r'</?[a-zA-Z_][a-zA-Z0-9_]*[^>]*>', '', text)

    # Decode common HTML entities
    html_entities = {
        '&amp;': '&', '&lt;': '<', '&gt;': '>',
        '&quot;': '"', '&apos;': "'", '&nbsp;': ' ',
    }
    for entity, char in html_entities.items():
        text = text.replace(entity, char)

    # Decode numeric HTML entities (&#NNN; and &#xHHH;), semicolon optional
    text = re.sub(r'&#(\d+);?', lambda m: chr(int(m.group(1))), text)
    text = re.sub(r'&#x([0-9a-fA-F]+);?', lambda m: chr(int(m.group(1), 16)), text)

    return text


# ============================================
# PROBLEM 3: Placeholder Text Removal
# ============================================

def remove_not_found_placeholder(text: str) -> str:
    """
    Remove 'not found' placeholder text.

    Handles entries like:
    - "compound formula. not found"
    - "compound formula. not found Additionally..."
    """
    # Remove standalone "not found"
    text = re.sub(r'\.\s*not found\s*(?=[A-Z]|$)', '. ', text)
    text = re.sub(r'\s+not found\s*$', '', text)
    text = re.sub(r'\s+not found\s+', ' ', text)

    return text


def remove_data_available_ending(text: str) -> str:
    """
    Remove 'has been reported in X with data available' endings.

    These endings provide no meaningful information for LLM training.
    """
    pattern = r'\s+has been reported in [^\.]+with data available\.?\s*$'
    text = re.sub(pattern, '.', text)

    # Also handle variant without "has been"
    pattern2 = r'\s+with data available\.?\s*$'
    text = re.sub(pattern2, '.', text)

    return text


def clean_placeholders(text: str) -> str:
    """
    Master function: apply all placeholder removals.
    """
    text = remove_not_found_placeholder(text)
    text = remove_data_available_ending(text)

    return text


# ============================================
# TEXT CLEANUP UTILITIES
# ============================================

def fix_spacing(text: str) -> str:
    """
    Fix common spacing issues after cleaning.
    """
    # Fix double periods
    text = re.sub(r'\.\.+', '.', text)

    # Fix multiple spaces
    text = re.sub(r'  +', ' ', text)

    # Fix space before period
    text = re.sub(r'\s+\.', '.', text)

    # Fix period followed by lowercase (likely missing space)
    # But be careful not to break abbreviations

    # Strip whitespace
    text = text.strip()

    return text


def fix_truncated_words(text: str) -> str:
    """
    Fix common word truncations that occur during text processing.

    These truncations happen when text is cleaned and combined, where
    trailing letters get removed along with punctuation.

    Examples:
        - "ingredien" -> "ingredient"
        - "arom" -> "aroma"
        - "flavou" -> "flavour"
    """
    replacements = {
        r'\bingredien(?=\s)': 'ingredient',
        r'\barom(?=\s|Additionally|According|It is)': 'aroma',
        r'\bflavou(?=\s)': 'flavour',
        r'\bdenaturan(?=\s)': 'denaturant',
        r'\bwin(?=\s|Additionally|According)': 'wine',
        r'\bmea(?=\s|Additionally|According)': 'meat',
    }

    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text)

    return text


# =============================================================================
# Text Processing
# =============================================================================

def clean_text(text: str) -> str:
    """Clean special characters in text."""
    if not text:
        return text
    # Smart quotes -> regular quotes
    text = text.replace('\u2019', "'").replace('\u2018', "'")
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    # Dashes -> regular dash
    text = text.replace('\u2013', '-').replace('\u2014', '-').replace('\u2010', '-')
    # Special spaces -> regular space
    text = text.replace('\xa0', ' ')
    # Remove control characters
    text = text.replace('\u200b', '')
    text = text.replace('\r', '')
    text = text.replace('\x8a', '')
    text = text.replace('\x96', '')
    text = text.replace('\x97', '')
    return text


def get_text_content(val) -> str:
    """Get text content as string, handling list/array."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, str):
        return clean_text(val.strip())
    if isinstance(val, (list, np.ndarray)):
        return clean_text(" ".join(str(item) for item in val).strip())
    return clean_text(str(val).strip())


def word_count(text: str) -> int:
    """Count words in text."""
    if not text:
        return 0
    return len(text.split())


# =============================================================================
# ID Processing
# =============================================================================

def flatten_ids(val) -> set:
    """Flatten ID field to a set of strings."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return set()
    if isinstance(val, str):
        return {val} if val.strip() else set()
    if isinstance(val, (list, np.ndarray)):
        return set(str(x) for x in val if x is not None and str(x).strip())
    return set()


# =============================================================================
# Name Extraction
# =============================================================================

def get_all_names(row) -> list:
    """Get all available names for a compound, ordered by preference (hmdb > kegg > pubchem)."""
    names = []
    for col in ['hmdb_name', 'kegg_name', 'pubchem_name']:
        name = get_text_content(row.get(col, ''))
        if name and name not in names:
            names.append(name)
    return names


def get_primary_name(row) -> str:
    """Get primary name for a compound (prefer hmdb > kegg > pubchem)."""
    for col in ['hmdb_name', 'kegg_name', 'pubchem_name']:
        name = get_text_content(row.get(col, ''))
        if name:
            return name
    return ""


def get_primary_name_with_source(row) -> tuple:
    """Get primary name and its source for a compound (prefer hmdb > kegg > pubchem).

    Returns:
        Tuple of (name, source) where source is 'hmdb', 'kegg', or 'pubchem'.
    """
    sources = {'hmdb_name': 'hmdb', 'kegg_name': 'kegg', 'pubchem_name': 'pubchem'}
    for col, source in sources.items():
        name = get_text_content(row.get(col, ''))
        if name:
            return name, source
    return "", ""


# =============================================================================
# Formatting
# =============================================================================

def format_list_naturally(names: list) -> str:
    """Format list of names naturally (e.g., 'A, B, and C')."""
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + ", and " + names[-1]
