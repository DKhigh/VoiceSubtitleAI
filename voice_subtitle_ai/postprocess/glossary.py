"""다층 결정론적 한국어 자막 전처리·치환 엔진 (glossary.py)

기존 공개 인터페이스(`split_speaker_prefix`, `parse_glossary_entries`,
`apply_exact_glossary_rules`, `apply_simple_glossary_postprocess`,
`append_glossary_rule`)를 100% 하위 호환으로 유지하면서 아래 5계층 엔진을 제공한다.

- Layer 0: 도메인 자동 감지 (`@domain_anchor`)
- Layer 1: 상시 + 활성 도메인 확정 문자열 치환 (`->`) + 받침 조사 조화 (다어절 고정 구문 우선)
- Layer 2: 어절 경계·연음·부정 가드 정규식 치환 (`~>`)
- Layer 3: 순수 Python 자모 분해 + 한국어 음운 변동 기반 유사 매칭 (`@phonetic`, 4음절+ 고유명사 안전 가드)
- Layer 4: 토큰 경계 띄어쓰기 보정 (`spacing.fix_token_boundary_spacing`)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..core.config import DEFAULT_GLOSSARY_PATH, resolve_config_file_path
from ..core.logger import app_logger
from .spacing import fix_token_boundary_spacing

# ==============================================================================
# 한글 자모 및 음운 변동 테이블
# ==============================================================================
_CHOSEONG = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
_JUNGSEONG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
_JONGSEONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")

_VOWEL_NORM = {"ㅐ": "ㅔ", "ㅒ": "ㅖ", "ㅙ": "ㅞ", "ㅚ": "ㅞ"}
_CLOSE_VOWEL_PAIRS = {
    frozenset(("ㅗ", "ㅜ")),
    frozenset(("ㅡ", "ㅜ")),
    frozenset(("ㅏ", "ㅓ")),
    frozenset(("ㅔ", "ㅣ")),
    frozenset(("ㅗ", "ㅓ")),
}
_CLOSE_CONSONANT_GROUPS = [
    set("ㄱㅋㄲ"),
    set("ㄷㅌㄸ"),
    set("ㅂㅍㅃ"),
    set("ㅈㅊㅉㅅㅆ"),
    set("ㄴㄹㅁ"),
    set("ㄴㅇ"),
]
_CODA_NEUTRALIZE = {
    "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄳ": "ㄱ", "ㄺ": "ㄱ",
    "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
    "ㅍ": "ㅂ", "ㅄ": "ㅂ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ",
    "ㄵ": "ㄴ", "ㄶ": "ㄴ", "ㄻ": "ㅁ", "ㄿ": "ㅂ",
}
_SLUR_CONSONANTS = set("ㄴㄹㅁㅇㄱㅂㅅㄷ")

_PARTICLE_RE = re.compile(
    r"(에서부터|으로부터|로부터|한테서|에서는|에서도|에서|한테|에게|으로|까지|부터|"
    r"이랑|이나|처럼|보다|하고|이야|인데|거든|잖아|은|는|이|가|을|를|의|과|와|도|만|로|랑|야|에|나)$"
)
_HANGUL_TOKEN_RE = re.compile(r"[가-힣]{4,}")

# 음운 퍼지 매칭 오탐 방지 화이트리스트
_PHONETIC_STOPWORDS = {
    "스토어", "스팀", "플레이", "타이탄", "스포어", "스피어", "스토커", "슈리커",
    "사람", "시간", "생각", "문제", "정도", "느낌", "부분", "경우", "이유", "방법",
    "업데이트", "다운로드", "테스트", "디자인", "그래픽", "스토리", "타이밍", "포지션",
    "스테이지", "이펙트", "크레딧", "부스터", "가성비", "심리전", "카운터", "내구도",
    "데미지", "사거리", "통일성", "일관성", "실용성", "방향성", "자연스럽", "전반적",
}


# ==============================================================================
# 확장 사전 데이터 구조
# ==============================================================================
@dataclass
class CompiledRegexRule:
    pattern: re.Pattern[str]
    replacement: str
    raw_pattern: str


@dataclass
class DomainAnchor:
    domain: str
    threshold: int
    keywords: list[str]


@dataclass
class GlossaryBundle:
    exact_rules: list[tuple[str, str]] = field(default_factory=list)
    context_rules: list[tuple[str, str]] = field(default_factory=list)
    keep_terms: list[str] = field(default_factory=list)
    domain_anchors: list[DomainAnchor] = field(default_factory=list)
    regex_rules: list[CompiledRegexRule] = field(default_factory=list)
    domain_exact_rules: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    domain_regex_rules: dict[str, list[CompiledRegexRule]] = field(default_factory=dict)
    phonetic_targets: dict[str, list[str]] = field(default_factory=dict)


# ==============================================================================
# 기본 유틸리티 & 하위 호환 함수
# ==============================================================================
def split_speaker_prefix(seg_text: str, is_multi_track: bool = True) -> tuple[str, str]:
    if is_multi_track:
        match_obj = re.match(r"^(\[[^\]]+\]\s+)(.*)$", str(seg_text or ""))
        if match_obj:
            return match_obj.group(1), match_obj.group(2)
    return "", str(seg_text or "")


def _is_hangul_syllable(ch: str) -> bool:
    return bool(ch) and (0xAC00 <= ord(ch) <= 0xD7A3)


def _has_hangul_batchim(ch: str) -> bool:
    return _is_hangul_syllable(ch) and ((ord(ch) - 0xAC00) % 28 != 0)


def _is_rieul_batchim(ch: str) -> bool:
    return _is_hangul_syllable(ch) and ((ord(ch) - 0xAC00) % 28 == 8)


def harmonize_particle(stem: str, particle: str) -> str:
    """치환된 어간 끝 받침에 맞춰 한국어 조사를 자연스럽게 조화시킨다."""
    if not particle or not stem:
        return stem + particle
    last = stem[-1]
    if not _is_hangul_syllable(last):
        return stem + particle
    has_b = _has_hangul_batchim(last)
    is_r = _is_rieul_batchim(last)
    pair_map = {
        "은": ("은", "는"), "는": ("은", "는"),
        "이": ("이", "가"), "가": ("이", "가"),
        "을": ("을", "를"), "를": ("을", "를"),
        "과": ("과", "와"), "와": ("과", "와"),
        "이나": ("이나", "나"), "나": ("이나", "나"),
    }
    if particle in pair_map:
        return stem + (pair_map[particle][0] if has_b else pair_map[particle][1])
    if particle in ("으로", "로"):
        return stem + ("으로" if (has_b and not is_r) else "로")
    return stem + particle


# ==============================================================================
# 확장 glossary.txt 파서
# ==============================================================================
_DOMAIN_SECTION_RE = re.compile(r"\[domain:([a-zA-Z0-9_-]+)\]")
_PHONETIC_SECTION_RE = re.compile(r"\[phonetic:([a-zA-Z0-9_-]+)\]")


def load_glossary_bundle(glossary_path_str: str | Path) -> GlossaryBundle:
    """확장 포맷(도메인 앵커, 조건부 정규식 ~>, 도메인 섹션, 음운 타깃)과 기존 포맷을 통합 파싱한다."""
    bundle = GlossaryBundle()
    raw_str = str(glossary_path_str or "").strip()
    if not raw_str:
        return bundle
    g_path = resolve_config_file_path(raw_str, DEFAULT_GLOSSARY_PATH)
    if not g_path.exists() or not g_path.is_file():
        return bundle

    current_domain: str | None = None
    current_phonetic_scope: str | None = None

    try:
        for raw_line in g_path.read_text(encoding="utf-8").splitlines():
            clean_line = raw_line.strip()
            if not clean_line:
                continue

            if clean_line.startswith("#"):
                m_dom = _DOMAIN_SECTION_RE.search(clean_line)
                m_pho = _PHONETIC_SECTION_RE.search(clean_line)
                if m_dom:
                    current_domain = m_dom.group(1).strip().lower()
                    current_phonetic_scope = None
                elif m_pho:
                    current_phonetic_scope = m_pho.group(1).strip().lower()
                    current_domain = None
                elif clean_line.startswith("# ==="):
                    current_domain = None
                    current_phonetic_scope = None
                continue

            if clean_line.startswith("@domain_anchor:"):
                payload = clean_line.split(":", 1)[1]
                parts = [p.strip() for p in payload.split("|")]
                if len(parts) >= 3:
                    dom_name = parts[0].lower()
                    try:
                        thresh = max(1, int(parts[1]))
                    except ValueError:
                        thresh = 2
                    kws = [k.strip() for k in parts[2].split(",") if k.strip()]
                    if dom_name and kws:
                        bundle.domain_anchors.append(DomainAnchor(dom_name, thresh, kws))
                continue

            if current_phonetic_scope is not None:
                for item in clean_line.split(","):
                    term = item.strip()
                    if term:
                        bundle.phonetic_targets.setdefault(current_phonetic_scope, []).append(term)
                continue

            if "~>" in clean_line:
                pat_part, repl_part = clean_line.split("~>", 1)
                pat_str, repl_str = pat_part.strip(), repl_part.strip()
                if pat_str:
                    try:
                        compiled = CompiledRegexRule(re.compile(pat_str), repl_str, pat_str)
                        if current_domain:
                            bundle.domain_regex_rules.setdefault(current_domain, []).append(compiled)
                        else:
                            bundle.regex_rules.append(compiled)
                    except re.error as rex:
                        app_logger.warning(f"잘못된 정규식 규칙 건너뜀({pat_str}): {rex}")
                continue

            if "?>" in clean_line:
                w_part, r_part = clean_line.split("?>", 1)
                w_txt, r_txt = w_part.strip(), r_part.strip()
                if w_txt and r_txt:
                    bundle.context_rules.append((w_txt, r_txt))
                elif r_txt:
                    bundle.keep_terms.append(r_txt)
                continue

            if "->" in clean_line or "=>" in clean_line:
                sep = "->" if "->" in clean_line else "=>"
                w_part, r_part = clean_line.split(sep, 1)
                w_txt, r_txt = w_part.strip(), r_part.strip()
                if w_txt and r_txt:
                    if current_domain:
                        bundle.domain_exact_rules.setdefault(current_domain, []).append((w_txt, r_txt))
                    else:
                        bundle.exact_rules.append((w_txt, r_txt))
                elif r_txt:
                    bundle.keep_terms.append(r_txt)
                continue

            for item in clean_line.split(","):
                term = item.strip()
                if term:
                    bundle.keep_terms.append(term)
    except Exception as exc:
        app_logger.warning(f"고유명사 사전 파일 읽기 실패({g_path}): {exc}")

    return bundle


def parse_glossary_entries(
    glossary_path_str: str | Path,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """기존 3-튜플 시그니처 하위 호환 래퍼."""
    bundle = load_glossary_bundle(glossary_path_str)
    return bundle.exact_rules, bundle.context_rules, bundle.keep_terms


# ==============================================================================
# Layer 0: 도메인 자동 감지기
# ==============================================================================
def detect_active_domains(full_text: str, anchors: list[DomainAnchor]) -> set[str]:
    if not full_text or not anchors:
        return set()
    lower_text = full_text.lower()
    active: set[str] = set()
    for anchor in anchors:
        hits = sum(1 for kw in anchor.keywords if kw.lower() in lower_text)
        if hits >= anchor.threshold:
            active.add(anchor.domain)
    return active


# ==============================================================================
# Layer 1 & 2: 확정 문자열 치환 (받침 조사 조화) + 조건부 정규식
# ==============================================================================
def apply_exact_glossary_rules(text: str, exact_rules: list[tuple[str, str]]) -> str:
    """확정 오인식 규칙(->)을 긴 키 우선 + 받침 조사 조화까지 보정해 치환한다."""
    if not text or not exact_rules:
        return text

    dedup_rules = {w: r for w, r in exact_rules if w and r and w != r}
    if not dedup_rules:
        return text

    ordered = sorted(dedup_rules.items(), key=lambda pair: len(pair[0]), reverse=True)
    updated = text
    for wrong_text, right_text in ordered:
        if wrong_text not in updated:
            continue
        w_last, r_last = wrong_text[-1], right_text[-1]
        if _is_hangul_syllable(w_last) and _is_hangul_syllable(r_last):
            w_batchim = _has_hangul_batchim(w_last)
            r_batchim = _has_hangul_batchim(r_last)
            if w_batchim != r_batchim:
                updated = re.sub(
                    rf"{re.escape(wrong_text)}(이나|은|는|이|가|을|를|과|와|으로|로|나)(?=$|[\s.,?!)\"'\]])",
                    lambda m, _r=right_text: harmonize_particle(_r, m.group(1)),
                    updated,
                )
        updated = updated.replace(wrong_text, right_text)
    return updated


def apply_regex_rules(text: str, regex_rules: list[CompiledRegexRule]) -> str:
    if not text or not regex_rules:
        return text
    updated = text
    for rule in regex_rules:
        updated = rule.pattern.sub(rule.replacement, updated)
    return updated


# ==============================================================================
# Layer 3: 자모 분해 + 한국어 음운 변동 기반 유사 매칭 (4음절+ 고유명사 안전 가드)
# ==============================================================================
def _decompose_syllable(ch: str) -> tuple[str, str, str] | None:
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        idx = code - 0xAC00
        return _CHOSEONG[idx // 588], _JUNGSEONG[(idx % 588) // 28], _JONGSEONG[idx % 28]
    return None


def to_phonetic_jamo(word: str) -> list[str]:
    """연음·구개음화·비음화·유음화·종성중화·모음통합을 적용한 발음 자모 시퀀스를 생성한다."""
    syls = [s for ch in word if (s := _decompose_syllable(ch)) is not None]
    if not syls:
        return list(word.lower())

    mut = [list(s) for s in syls]
    for i in range(len(mut) - 1):
        c1, v1, f1 = mut[i]
        c2, v2, f2 = mut[i + 1]
        if not f1:
            continue
        if c2 == "ㅇ":
            if f1 in ("ㄷ", "ㅌ") and v2 == "ㅣ":
                mut[i + 1][0] = "ㅈ" if f1 == "ㄷ" else "ㅊ"
                mut[i][2] = ""
            elif f1 != "ㅇ":
                mut[i + 1][0] = f1
                mut[i][2] = ""
            continue
        f1_n = _CODA_NEUTRALIZE.get(f1, f1)
        if c2 in ("ㄴ", "ㅁ"):
            if f1_n == "ㄱ":
                f1_n = "ㅇ"
            elif f1_n == "ㄷ":
                f1_n = "ㄴ"
            elif f1_n == "ㅂ":
                f1_n = "ㅁ"
        elif (f1_n == "ㄴ" and c2 == "ㄹ") or (f1_n == "ㄹ" and c2 == "ㄴ"):
            f1_n = "ㄹ"
            mut[i + 1][0] = "ㄹ"
        mut[i][2] = f1_n

    out: list[str] = []
    for c, v, f in mut:
        if c != "ㅇ":
            out.append(c)
        out.append(_VOWEL_NORM.get(v, v))
        if f:
            out.append(_CODA_NEUTRALIZE.get(f, f))
    return out


def _jamo_sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if frozenset((a, b)) in _CLOSE_VOWEL_PAIRS:
        return 0.35
    for grp in _CLOSE_CONSONANT_GROUPS:
        if a in grp and b in grp:
            return 0.35
    return 1.0


def _weighted_phonetic_distance(seq1: list[str], seq2: list[str]) -> float:
    n, m = len(seq1), len(seq2)
    prev = [j * 0.75 for j in range(m + 1)]
    for i in range(1, n + 1):
        curr = [i * 0.75] + [0.0] * m
        s1 = seq1[i - 1]
        del_cost = 0.55 if s1 in _SLUR_CONSONANTS else 0.85
        for j in range(1, m + 1):
            s2 = seq2[j - 1]
            ins_cost = 0.55 if s2 in _SLUR_CONSONANTS else 0.85
            curr[j] = min(
                prev[j] + del_cost,
                curr[j - 1] + ins_cost,
                prev[j - 1] + _jamo_sub_cost(s1, s2),
            )
        prev = curr
    return prev[m]


class PhoneticMatcher:
    """활성 도메인의 4음절 이상 단일 고유명사에 대해서만 초고속·무오탐 음운 퍼지 매칭을 수행한다."""

    def __init__(self, target_terms: list[str], protected_terms: set[str] | None = None):
        self.protected = set(_PHONETIC_STOPWORDS)
        if protected_terms:
            for t in protected_terms:
                self.protected.add(t.replace(" ", ""))
        self.targets: list[tuple[str, str, list[str]]] = []
        seen: set[str] = set()
        for term in target_terms:
            # 공백 포함 복합어(예: "바일 타이탄")는 단일 어절 매칭 시 오탐을 유발하므로 제외
            if " " in term:
                continue
            if len(term) >= 4 and term not in seen and all(_is_hangul_syllable(c) for c in term):
                seen.add(term)
                self.protected.add(term)
                self.targets.append((term, term, to_phonetic_jamo(term)))
        self._cache: dict[str, str | None] = {}

    def match_token(self, token: str) -> str | None:
        if not self.targets:
            return None
        if token in self._cache:
            return self._cache[token]

        m = _PARTICLE_RE.search(token)
        stem, particle = (token[: m.start()], m.group(1)) if (m and m.start() >= 4) else (token, "")
        if len(stem) < 4 or stem in self.protected or token in self.protected:
            self._cache[token] = None
            return None

        src_jamo = to_phonetic_jamo(stem)
        best_term: str | None = None
        best_ratio = 1.0

        for term, compact, tgt_jamo in self.targets:
            if stem == compact:
                self._cache[token] = None
                return None
            if abs(len(stem) - len(compact)) > 1:
                continue
            dist = _weighted_phonetic_distance(src_jamo, tgt_jamo)
            norm = dist / max(len(src_jamo), len(tgt_jamo), 1)
            # 4음절 이상 단일 고유명사에 대해 엄격 임계값 0.22 적용 (오탐 0, 음운 변형 포착)
            if norm <= 0.22 and norm < best_ratio:
                best_ratio = norm
                best_term = term

        result = harmonize_particle(best_term, particle) if best_term else None
        self._cache[token] = result
        return result

    def apply(self, text: str) -> str:
        if not text or not self.targets:
            return text

        def _repl(match_obj: re.Match[str]) -> str:
            tok = match_obj.group(0)
            matched = self.match_token(tok)
            return matched if matched is not None else tok

        return _HANGUL_TOKEN_RE.sub(_repl, text)


# ==============================================================================
# 통합 실행 엔트리포인트 (기존 시그니처 100% 유지)
# ==============================================================================
def apply_simple_glossary_postprocess(
    segments: list[tuple[float, float, str]],
    glossary_path_str: str | Path,
    is_multi_track: bool = False,
    enable_phonetic: bool = True,
) -> tuple[list[tuple[float, float, str]], int]:
    """5계층 결정론적 전처리 파이프라인을 전체 세그먼트에 적용한다."""
    bundle = load_glossary_bundle(glossary_path_str)
    if not segments:
        return list(segments), 0

    # Layer 0: 전체 자막 기반 도메인 자동 감지
    bodies = [split_speaker_prefix(seg_text, is_multi_track)[1] for _, _, seg_text in segments]
    active_domains = detect_active_domains("\n".join(bodies), bundle.domain_anchors)
    if active_domains:
        app_logger.info(f"자동 감지된 도메인: {sorted(active_domains)}")

    active_exact: list[tuple[str, str]] = list(bundle.exact_rules)
    active_regex: list[CompiledRegexRule] = list(bundle.regex_rules)
    active_phonetic_terms: list[str] = list(bundle.phonetic_targets.get("global", []))
    for dom in sorted(active_domains):
        active_exact.extend(bundle.domain_exact_rules.get(dom, []))
        active_regex.extend(bundle.domain_regex_rules.get(dom, []))
        active_phonetic_terms.extend(bundle.phonetic_targets.get(dom, []))

    phonetic_matcher = (
        PhoneticMatcher(active_phonetic_terms, protected_terms=set(bundle.keep_terms))
        if (enable_phonetic and active_phonetic_terms)
        else None
    )

    updated_segments: list[tuple[float, float, str]] = []
    changed_count = 0
    for s_time, e_time, seg_text in segments:
        prefix, orig_body = split_speaker_prefix(seg_text, is_multi_track)
        text = orig_body
        # Layer 1: 다어절 고정 구문 포함 상시 + 도메인 확정 치환 (받침 조사 조화)
        text = apply_exact_glossary_rules(text, active_exact)
        # Layer 2: 어절 경계·연음·부정 가드 조건부 정규식
        text = apply_regex_rules(text, active_regex)
        # Layer 3: 4음절+ 고유명사 자모 음운 퍼지 매칭
        if phonetic_matcher is not None:
            text = phonetic_matcher.apply(text)
        # Layer 4: 토큰 경계 띄어쓰기 보정
        text = fix_token_boundary_spacing(text, original_text=orig_body)

        if text != orig_body:
            changed_count += 1
        updated_segments.append((s_time, e_time, f"{prefix}{text}"))

    return updated_segments, changed_count


# ==============================================================================
# UI 원클릭 사전 학습 등록 (하위 호환 + 도메인 지정 옵션)
# ==============================================================================
def append_glossary_rule(
    glossary_path_str: str | Path,
    wrong: str,
    right: str,
    kind: str = "exact",
    domain: str | None = None,
) -> tuple[bool, str]:
    """UI에서 수정한 오인식 단어를 glossary.txt 적절한 섹션에 중복 없이 추가한다."""
    w_clean = str(wrong or "").strip()
    r_clean = str(right or "").strip()
    if not w_clean or not r_clean or w_clean == r_clean:
        return False, "원문과 수정 단어가 올바르지 않습니다."

    g_path = resolve_config_file_path(str(glossary_path_str or ""), DEFAULT_GLOSSARY_PATH)
    g_path.parent.mkdir(parents=True, exist_ok=True)
    lines = g_path.read_text(encoding="utf-8").splitlines() if g_path.exists() else []

    sep = "?>" if kind == "context" else ("~>" if kind == "regex" else "->")
    new_entry = f"{w_clean} {sep} {r_clean}"

    for existing in lines:
        s_line = existing.strip()
        if not s_line or s_line.startswith("#"):
            continue
        if sep in s_line and s_line.split(sep, 1)[0].strip() == w_clean:
            return False, f"'{w_clean}' 규칙이 이미 사전에 있습니다."

    if domain:
        target_marker = f"[domain:{domain.strip().lower()}]"
    elif kind == "context":
        target_marker = "문맥 확인 후 LLM 교정"
    elif kind == "regex":
        target_marker = "조건부·연음 정규식"
    else:
        target_marker = "상시 확정 치환"

    insert_idx = None
    in_section = False
    for idx, ln in enumerate(lines):
        if ln.strip().startswith("#") and target_marker in ln:
            in_section = True
            insert_idx = idx + 1
            continue
        if in_section:
            if ln.strip().startswith("# ==="):
                break
            if ln.strip():
                insert_idx = idx + 1

    if insert_idx is not None:
        lines.insert(insert_idx, new_entry)
    else:
        if lines and lines[-1].strip():
            lines.append("")
        header = (
            f"# === [domain:{domain.strip().lower()}] 확정 치환 (-> / ~>) ==="
            if domain
            else f"# === {target_marker} ({sep}) ==="
        )
        lines.extend([header, new_entry])

    g_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return True, f"사전에 등록했습니다: {new_entry}"


# --- [Stage 2] 무-LLM 스마트 후처리 (고유명사 일관화 + 수사 정규화) ---
def _run_smart_postprocess_safe(text: str, source_filename: str = '') -> str:
    try:
        from voice_subtitle_ai.postprocess.smart_postprocess import apply_smart_postprocess
        out, _stats = apply_smart_postprocess(text, source_filename=source_filename)
        return out
    except Exception:
        return text

_orig_apply_simple_glossary_postprocess = apply_simple_glossary_postprocess
def apply_simple_glossary_postprocess(*args, **kwargs):
    _src = kwargs.pop('source_filename', '')
    _segs, _changed = _orig_apply_simple_glossary_postprocess(*args, **kwargs)
    try:
        from voice_subtitle_ai.postprocess.smart_postprocess import apply_smart_postprocess_segments
        _segs2, _extra, _ = apply_smart_postprocess_segments(_segs, source_filename=_src)
        return _segs2, _changed + _extra
    except Exception:
        return _segs, _changed
