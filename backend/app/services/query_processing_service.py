"""
Deterministic Query Processing Service (Phase 3C).

Provides:
- Original query preservation (always kept as variants[0] and used for reranking & notes)
- Safe Unicode/whitespace normalisation preserving math, code, identifiers & negations
- Conservative academic acronym expansion with domain-aware ambiguity handling
- Conservative multi-concept / comparison query decomposition
- Deduplicated, bounded query variant generation for multi-query retrieval

Does NOT call any external LLM. Does NOT claim comprehensive acronym coverage.
"""

import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

# Unambiguous core CS / Networks / OS / ML acronyms (conservative, maintainable map).
UNAMBIGUOUS_ACRONYMS: Dict[str, str] = {
    "TCP": "Transmission Control Protocol",
    "UDP": "User Datagram Protocol",
    "DNS": "Domain Name System",
    "HTTP": "Hypertext Transfer Protocol",
    "HTTPS": "Hypertext Transfer Protocol Secure",
    "TLS": "Transport Layer Security",
    "ARP": "Address Resolution Protocol",
    "ICMP": "Internet Control Message Protocol",
    "DHCP": "Dynamic Host Configuration Protocol",
    "CIDR": "Classless Inter-Domain Routing",
    "BGP": "Border Gateway Protocol",
    "OSPF": "Open Shortest Path First",
    "VLAN": "Virtual Local Area Network",
    "CRC": "Cyclic Redundancy Check",
    "AIMD": "Additive Increase Multiplicative Decrease",
    "GBN": "Go-Back-N",
    "LPM": "Longest Prefix Match",
    "TCAM": "Ternary Content-Addressable Memory",
    "NAPT": "Network Address Port Translation",
    "PAT": "Port Address Translation",
    "OS": "Operating System",
    "PCB": "Process Control Block",
    "TLB": "Translation Lookaside Buffer",
    "MMU": "Memory Management Unit",
    "DMA": "Direct Memory Access",
    "IRQ": "Interrupt Request",
    "LRU": "Least Recently Used",
    "LFU": "Least Frequently Used",
    "FIFO": "First In First Out",
    "SJF": "Shortest Job First",
    "SRTF": "Shortest Remaining Time First",
    "MLFQ": "Multi-Level Feedback Queue",
    "WAL": "Write-Ahead Log",
    "RAID": "Redundant Array of Independent Disks",
    "IPC": "Inter-Process Communication",
    "SVM": "Support Vector Machine",
    "CNN": "Convolutional Neural Network",
    "RNN": "Recurrent Neural Network",
    "LSTM": "Long Short-Term Memory",
    "PCA": "Principal Component Analysis",
    "LDA": "Linear Discriminant Analysis",
    "SGD": "Stochastic Gradient Descent",
    "MSE": "Mean Squared Error",
    "OLS": "Ordinary Least Squares",
    "DBSCAN": "Density-Based Spatial Clustering of Applications with Noise",
    "BCNF": "Boyce-Codd Normal Form",
    "ACID": "Atomicity Consistency Isolation Durability",
}

# Ambiguous acronyms are expanded ONLY when contextual domain cues match unambiguously.
AMBIGUOUS_ACRONYMS: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = {
    "ML": [
        ("Machine Learning", ("learning", "model", "neural", "classifier", "regression", "training", "feature", "dataset", "supervised")),
        ("Maximum Likelihood", ("likelihood", "estimator", "estimation", "mle", "probability", "gaussian", "bayesian", "parameter")),
    ],
    "IP": [
        ("Internet Protocol", ("network", "router", "packet", "ipv4", "ipv6", "subnet", "cidr", "tcp", "udp", "address")),
        ("Instruction Pointer", ("register", "cpu", "assembly", "stack", "pcb", "program counter")),
    ],
    "MAC": [
        ("Media Access Control", ("ethernet", "switch", "arp", "frame", "link", "lan", "wifi", "802")),
        ("Message Authentication Code", ("hmac", "crypto", "cryptographic", "cipher", "integrity", "tls", "hash")),
    ],
    "RR": [
        ("Round Robin", ("schedule", "scheduler", "scheduling", "quantum", "cpu", "fifo", "queue", "process")),
    ],
    "NN": [
        ("Neural Network", ("layer", "backprop", "gradient", "activation", "deep", "cnn", "rnn", "weight", "epoch")),
        ("Nearest Neighbor", ("distance", "knn", "k-nn", "euclidean", "centroid", "cluster")),
    ],
    "PR": [
        ("Precision-Recall", ("curve", "auc", "classifier", "imbalance", "threshold", "precision", "recall", "f1")),
    ],
}

# Conservative spelling variations commonly typed by students
_SPELLING_NORMALIZATIONS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bback\s+propagation\b", re.IGNORECASE), "backpropagation"),
    (re.compile(r"\bmulti\s+level\b", re.IGNORECASE), "multi-level"),
    (re.compile(r"\bdead\s+lock\b", re.IGNORECASE), "deadlock"),
    (re.compile(r"\bsub\s+net\b", re.IGNORECASE), "subnet"),
    (re.compile(r"\bover\s+fitting\b", re.IGNORECASE), "overfitting"),
    (re.compile(r"\bunder\s+fitting\b", re.IGNORECASE), "underfitting"),
]

_NEGATION_WORDS = {"not", "no", "never", "without", "except", "neither", "nor", "isn't", "doesn't", "cannot"}

# Token matcher preserving identifiers, acronyms, numbers, and avoiding partial-word hits
_ACRONYM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Z]{2,6})(?![A-Za-z0-9_])")

_COMPARISON_PATTERNS: List[re.Pattern] = [
    re.compile(r"^\s*(?:compare|contrast)\s+(?:the\s+)?(.+?)\s+(?:and|with|vs\.?|versus|to)\s+(?:the\s+)?(.+?)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"^\s*(?:what\s+(?:is|are)\s+the\s+)?differences?\s+between\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+?)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"^\s*(.+?)\s+(?:vs\.?|versus)\s+(.+?)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"^\s*(?:explain|describe|define)\s+(?:both\s+)?(.+?)\s+and\s+(.+?)\s*[?.!]*$", re.IGNORECASE),
]

_LEADING_VERB_RE = re.compile(
    r"^(?:explain|describe|define|compare|contrast|what\s+is|what\s+are|how\s+does|how\s+do|why\s+does|difference\s+between)\s+",
    re.IGNORECASE,
)


def normalize_query(query: str) -> str:
    """
    Deterministically normalize whitespace and safe Unicode typography while preserving
    mathematical notation, code identifiers, operators (!=, <=, C++), acronyms, and negations.
    """
    if not query:
        return ""
    # NFC preserves math symbols, Greek letters, and diacritics consistently
    text = unicodedata.normalize("NFC", str(query))
    # Replace typographic quotes and non-breaking spaces safely
    text = (
        text.replace("\u00a0", " ")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    # Collapse repeated whitespace without touching punctuation/operators
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _apply_spelling_variant(normalized_query: str) -> Optional[str]:
    candidate = normalized_query
    changed = False
    for pattern, repl in _SPELLING_NORMALIZATIONS:
        new_cand, count = pattern.subn(repl, candidate)
        if count > 0:
            candidate = new_cand
            changed = True
    return candidate if changed else None


def _resolve_ambiguous_acronym(
    acronym: str,
    context_text: str,
) -> Optional[str]:
    options = AMBIGUOUS_ACRONYMS.get(acronym)
    if not options:
        return None
    # Replace filename separators so cues match e.g. machine_learning_classifier.pdf
    ctx_lower = re.sub(r"[_\-./]+", " ", context_text.lower())
    scored: List[Tuple[int, str]] = []
    for expansion, cues in options:
        hits = sum(1 for cue in cues if re.search(rf"\b{re.escape(cue)}\b", ctx_lower))
        if hits > 0:
            scored.append((hits, expansion))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    # Require an unambiguous winner (strictly more cue hits than runner-up)
    if len(scored) == 1 or scored[0][0] > scored[1][0]:
        return scored[0][1]
    return None


def expand_acronyms(
    query: str,
    document_hint: Optional[str] = None,
    max_expansions: int = 3,
) -> Dict[str, Any]:
    """
    Conservatively expand known academic acronyms while keeping original acronyms intact.
    Skips ambiguous acronyms unless domain cues uniquely disambiguate them.
    """
    norm = normalize_query(query)
    if not norm:
        return {"expanded_query": "", "applied_expansions": [], "ambiguous_skipped": []}

    context_text = f"{norm} {document_hint or ''}"
    found_tokens: List[str] = []
    seen_tok = set()
    for m in _ACRONYM_TOKEN_RE.finditer(norm):
        tok = m.group(1)
        if tok not in seen_tok:
            seen_tok.add(tok)
            found_tokens.append(tok)

    applied: List[Dict[str, str]] = []
    ambiguous_skipped: List[str] = []
    additions: List[str] = []

    for tok in found_tokens:
        if len(applied) >= max(0, int(max_expansions)):
            break
        # Check unambiguous only if NOT listed as ambiguous
        if tok in AMBIGUOUS_ACRONYMS:
            resolved = _resolve_ambiguous_acronym(tok, context_text)
            if resolved and resolved.lower() not in norm.lower():
                applied.append({"acronym": tok, "expansion": resolved, "mode": "contextual"})
                additions.append(resolved)
            elif not resolved:
                ambiguous_skipped.append(tok)
        elif tok in UNAMBIGUOUS_ACRONYMS:
            expansion = UNAMBIGUOUS_ACRONYMS[tok]
            if expansion.lower() not in norm.lower():
                applied.append({"acronym": tok, "expansion": expansion, "mode": "unambiguous"})
                additions.append(expansion)

    if not additions:
        return {
            "expanded_query": norm,
            "applied_expansions": [],
            "ambiguous_skipped": ambiguous_skipped,
        }

    # Append expansions while preserving original acronym terms intact
    expanded = f"{norm} ({'; '.join(additions)})"
    return {
        "expanded_query": expanded,
        "applied_expansions": applied,
        "ambiguous_skipped": ambiguous_skipped,
    }


def _clean_subquery_clause(clause: str) -> str:
    cleaned = clause.strip(" ,;:.?!")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _has_negation(text: str) -> bool:
    words = {w.strip(".,;:?!'\"") for w in text.lower().split()}
    return bool(words & _NEGATION_WORDS)


def decompose_multi_concept_query(query: str, max_subqueries: int = 2) -> Dict[str, Any]:
    """
    Conservatively decompose clearly identifiable comparison or dual-concept queries.
    Refuses decomposition when negations are present or parts are too long/short/uncertain.
    """
    norm = normalize_query(query)
    if not norm or _has_negation(norm):
        return {"decomposition_applied": False, "subqueries": []}

    # Strip trailing qualifiers like "in operating systems" or "regression" cleanly when shared
    for pat in _COMPARISON_PATTERNS:
        m = pat.match(norm)
        if not m:
            continue
        left = _clean_subquery_clause(m.group(1))
        right = _clean_subquery_clause(m.group(2))
        left_core = _LEADING_VERB_RE.sub("", left).strip()
        right_core = _LEADING_VERB_RE.sub("", right).strip()

        # Refuse if either side is empty, too short, contains another "and", or is overly verbose
        if not left_core or not right_core:
            continue
        if len(left_core) < 2 or len(right_core) < 2:
            continue
        if len(left_core.split()) > 8 or len(right_core.split()) > 8:
            continue
        if re.search(r"\band\b", left_core, re.IGNORECASE) or re.search(r"\band\b", right_core, re.IGNORECASE):
            continue

        # Propagate shared trailing noun only for tight compound forms like:
        # "Ridge and Lasso regression" -> "Ridge regression", "Lasso regression"
        # "deadlock prevention and avoidance" -> "deadlock prevention", "deadlock avoidance"
        l_words = left_core.split()
        r_words = right_core.split()
        sub_left, sub_right = left_core, right_core
        if len(l_words) == 1 and len(r_words) == 2:
            sub_left = f"{left_core} {r_words[1]}"
        elif len(l_words) == 2 and len(r_words) == 1:
            sub_right = f"{l_words[0]} {right_core}"

        subs = []
        seen = set()
        for sq in (sub_left, sub_right):
            key = sq.lower()
            if key not in seen and key != norm.lower():
                seen.add(key)
                subs.append(sq)
        if len(subs) >= 2:
            return {
                "decomposition_applied": True,
                "subqueries": subs[: max(1, int(max_subqueries))],
            }

    return {"decomposition_applied": False, "subqueries": []}


def process_query(
    query: str,
    enable_normalization: bool = True,
    enable_acronym_expansion: bool = True,
    enable_decomposition: bool = True,
    max_variants: int = 4,
    document_hint: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a controlled, deduplicated set of retrieval query variants while preserving
    the exact original query as variants[0].
    """
    t0 = time.perf_counter()
    original = query if query is not None else ""
    if not original.strip():
        return {
            "original_query": original,
            "normalized_query": "",
            "expanded_query": "",
            "variants": [],
            "subqueries": [],
            "applied_expansions": [],
            "ambiguous_skipped": [],
            "decomposition_applied": False,
            "query_processing_applied": False,
            "processing_duration_ms": 0.0,
        }

    norm = normalize_query(original) if enable_normalization else original
    spell_variant = _apply_spelling_variant(norm) if enable_normalization else None

    applied_expansions: List[Dict[str, str]] = []
    ambiguous_skipped: List[str] = []
    expanded = norm
    if enable_acronym_expansion:
        exp_info = expand_acronyms(norm, document_hint=document_hint)
        expanded = exp_info["expanded_query"]
        applied_expansions = exp_info["applied_expansions"]
        ambiguous_skipped = exp_info["ambiguous_skipped"]

    decomposition_applied = False
    subqueries: List[str] = []
    if enable_decomposition:
        dec = decompose_multi_concept_query(norm)
        decomposition_applied = dec["decomposition_applied"]
        subqueries = dec["subqueries"]

    # Assemble deduplicated variants with original query ALWAYS first
    eff_max = max(1, int(max_variants))
    variants: List[str] = []
    seen_keys = set()

    def _add_variant(v: Optional[str], preserve_exact: bool = False):
        if not v or not v.strip() or len(variants) >= eff_max:
            return
        dedup_key = re.sub(r"\s+", " ", v.strip()).lower()
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            variants.append(v if preserve_exact else v.strip())

    _add_variant(original, preserve_exact=True)
    if enable_normalization:
        _add_variant(norm)
        _add_variant(spell_variant)
    if enable_acronym_expansion and applied_expansions:
        _add_variant(expanded)
    if enable_decomposition:
        for sq in subqueries:
            _add_variant(sq)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    applied_flag = bool(
        len(variants) > 1 or norm != original or applied_expansions or decomposition_applied
    )
    return {
        "original_query": original,
        "normalized_query": norm,
        "expanded_query": expanded,
        "variants": variants,
        "subqueries": subqueries,
        "applied_expansions": applied_expansions,
        "ambiguous_skipped": ambiguous_skipped,
        "decomposition_applied": decomposition_applied,
        "query_processing_applied": applied_flag,
        "processing_duration_ms": elapsed_ms,
    }
