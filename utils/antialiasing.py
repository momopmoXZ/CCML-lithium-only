import pandas as pd
import os
import re
import json
from pathlib import Path

from rapidfuzz import fuzz, process as rf_process

project_root = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# CONFIG & NOISE
# ---------------------------------------------------------------------------
_INVALID = {"", "0", "nan", "none", "n/a", "na", "null", "-", "unknown",
            "not reported", "not specified"}

_LEGAL = re.compile(
    r'\b(inc|ltd|llc|corp|co|plc|gmbh|ag|sa|s\.a|s\.a\.|pty|nv|bv|ab|as|asa|'
    r'sas|spa|kk|se|pjsc|ojsc|'
    r'limited|corporation|company|holdings?|group|'
    r'internacional|international|'
    r'industri(?:al|es|a)?|'
    r'sociedad\s+anonima|sociedad\s+an[oó]nima|'
    r'sociedad\s+de\s+responsabilidad\s+limitada|'
    r'compan[ií]a|cia|ltda|s\.r\.l|srl|'
    # Generic noise words
    r'resources?|minerals?|mining|energy|lithium|battery|batteries|'
    r'new\s+energy|new\s+material|technology|technologies|tech|'
    r'manufacture|manufacturing|materials?|solutions?|ventures?|'
    r'projects?|enterprises?|partners?|associates?|'
    r'import(?:s|adora)?|export(?:s|adora)?|'
    r'comercial|comercio|industrias?|servicios?)\b\.?',
    flags=re.IGNORECASE
)

_GEO_NOISE = re.compile(
    r'\b(de|del|der|la|las|los|van|von|y|e|et|und|and|the|of)\b',
    flags=re.IGNORECASE
)

_GEO_SIGNAL = {
    'north', 'south', 'east', 'west',
    'norte', 'sur', 'este', 'oeste',
    'northern', 'southern', 'eastern', 'western',
}

_PUNCT = re.compile(r'[^\w\s]')
_WS = re.compile(r'\s+')

def _norm(name):
    """Full normalisation: legal suffix strip + geo noise + punctuation + lowercase."""
    if not name or (isinstance(name, float) and pd.isna(name)):
        return ""
    s = str(name).replace('\xa0', ' ').replace('™', '').strip()
    s = _LEGAL.sub(' ', s)
    s = _GEO_NOISE.sub(' ', s)
    s = _PUNCT.sub(' ', s)
    return _WS.sub(' ', s.lower()).strip()

def _tsort(s):
    return ' '.join(sorted(s.split()))

class FuzzyResolver:
    """
    Advanced Name Resolver for Supply Chain Nodes.
    Implements Task 1 requirements: Rapidfuzz, abbreviation expansion, directional signals,
    and a three-tier threshold (Auto/Review/Reject).
    """
    def __init__(self, canonical_names=None, cache_path=None, review_path=None):
        self.canonical_names = canonical_names if canonical_names is not None else []
        self.cache_path = Path(cache_path) if cache_path else project_root / "utils" / "fuzzy_match_cache.csv"
        self.review_path = Path(review_path) if review_path else project_root / "utils" / "fuzzy_review_queue.csv"
        
        self.norms = [(_norm(c), c) for c in self.canonical_names if self._is_valid(c)]
        self.abbrevs = self._build_abbrev()
        
        self._cache = self._load_cache()
        self._review_queue = []
        
    def _is_valid(self, val):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return False
        return str(val).strip().lower() not in _INVALID

    def _build_abbrev(self):
        acc = {}
        for c in self.canonical_names:
            n = _norm(c)
            tokens = n.split()
            if len(tokens) < 2:
                continue
            abbrev = ''.join(t[0] for t in tokens if t not in _GEO_SIGNAL and len(t) > 1)
            if len(abbrev) >= 2:
                acc.setdefault(abbrev, [])
                if n not in acc[abbrev]:
                    acc[abbrev].append(n)
        return {k: v[0] for k, v in acc.items() if len(v) == 1}

    def _load_cache(self):
        if self.cache_path.exists():
            try:
                df = pd.read_csv(self.cache_path)
                return dict(zip(df['input'].astype(str).str.lower(), df['resolved']))
            except Exception as e:
                print(f"[FuzzyResolver] Cache load failed: {e}")
                return {}
        return {}

    def _save_cache(self):
        try:
            df = pd.DataFrame(list(self._cache.items()), columns=['input', 'resolved'])
            df.to_csv(self.cache_path, index=False)
        except Exception as e:
            print(f"[FuzzyResolver] Failed to save cache: {e}")

    def save_review_queue(self):
        if not self._review_queue:
            return
        try:
            new_df = pd.DataFrame(self._review_queue)
            if self.review_path.exists():
                old_df = pd.read_csv(self.review_path)
                final_df = pd.concat([old_df, new_df]).drop_duplicates(subset=['input', 'best_match'])
            else:
                final_df = new_df
            final_df.to_csv(self.review_path, index=False)
            print(f"[FuzzyResolver] Logged {len(new_df)} items to review queue: {self.review_path.name}")
            self._review_queue = []
        except Exception as e:
            print(f"[FuzzyResolver] Failed to save review queue: {e}")

    def _expand(self, norm):
        if norm in self.abbrevs:
            return self.abbrevs[norm]
        tokens = norm.split()
        base = ' '.join(t for t in tokens if t not in _GEO_SIGNAL)
        geo = ' '.join(t for t in tokens if t in _GEO_SIGNAL)
        if base in self.abbrevs:
            return (self.abbrevs[base] + ' ' + geo).strip()
        return norm

    def resolve(self, name):
        if not self._is_valid(name):
            return ""
            
        raw = str(name).strip()
        key = raw.lower()
        if key in self._cache:
            return self._cache[key]

        # Handle JV splitting
        if "/" in raw:
            parts = [self.resolve(p.strip()) for p in raw.split("/")]
            result = " / ".join([p for p in parts if p])
            self._cache[key] = result
            return result

        norm = _norm(raw)
        expanded = self._expand(norm) if norm else norm
        if not expanded:
            self._cache[key] = raw
            return raw

        input_geo = {t for t in expanded.split() if t in _GEO_SIGNAL}
        best_name, best_score = None, 0.0

        results = rf_process.extract(
            _tsort(expanded),
            [_tsort(cn) for cn, _ in self.norms],
            scorer=fuzz.token_sort_ratio,
            limit=5
        )
        for _, sc, idx in results:
            cn, cr = self.norms[idx]
            cg = {t for t in cn.split() if t in _GEO_SIGNAL}
            if input_geo and cg and input_geo == cg:
                sc = min(100, sc + 8)
            elif input_geo and cg and not input_geo & cg:
                sc = max(0, sc - 15)
            if sc > best_score:
                best_score, best_name = sc, cr

        if best_score >= 90:
            result = best_name
            self._cache[key] = result
        elif best_score >= 72:
            result = raw
            self._review_queue.append({
                'input': raw,
                'norm': norm,
                'expanded': expanded,
                'best_match': best_name,
                'score': round(best_score, 1)
            })
        else:
            result = raw

        return result

_resolver = None

def build_resolver(names):
    global _resolver
    _resolver = FuzzyResolver(list(set(names)))
    return _resolver

def standardize_name(name):
    if _resolver:
        return _resolver.resolve(name)
    return _norm(name)
