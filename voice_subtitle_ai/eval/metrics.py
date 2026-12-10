import difflib
import re
from collections import defaultdict
from typing import Any

from ..postprocess.glossary import (
    _PHONETIC_STOPWORDS,
    _weighted_phonetic_distance,
    apply_exact_glossary_rules,
    load_glossary_bundle,
    to_phonetic_jamo,
)

_PUNCT_RE = re.compile(r"[.,?!~\"'()\[\]{}…·\-:;`<>]+")
_SPEAKER_TAG_RE = re.compile(r"^\[[^\]]+\]\s*")
_KO_SINGLE_CHAR_STOPWORDS = {"나", "너", "저", "그", "이", "뭐", "왜", "좀", "더", "다", "안", "못", "잘", "한", "두", "세"}


def normalize_ko_text(text: str, strip_spaces: bool = False) -> str:
    clean = _SPEAKER_TAG_RE.sub("", str(text or "").strip())
    clean = _PUNCT_RE.sub(" ", clean).lower()
    clean = re.sub(r"\s+", "" if strip_spaces else " ", clean).strip()
    return clean


def levenshtein_distance(seq_a: str | list[str], seq_b: str | list[str]) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer_metrics(ref_text: str, hyp_text: str) -> dict[str, float | int]:
    ref_ns = normalize_ko_text(ref_text, strip_spaces=True)
    hyp_ns = normalize_ko_text(hyp_text, strip_spaces=True)
    ref_sp = normalize_ko_text(ref_text, strip_spaces=False)
    hyp_sp = normalize_ko_text(hyp_text, strip_spaces=False)

    err_ns = levenshtein_distance(ref_ns, hyp_ns)
    err_sp = levenshtein_distance(ref_sp, hyp_sp)
    len_ns = max(1, len(ref_ns))
    len_sp = max(1, len(ref_sp))

    return {
        "err_nospace": err_ns,
        "ref_chars_nospace": len(ref_ns),
        "cer_nospace": round(err_ns / len_ns, 4),
        "err_spaced": err_sp,
        "ref_chars_spaced": len(ref_sp),
        "cer_spaced": round(err_sp / len_sp, 4),
    }


def normalized_phonetic_distance(word_a: str, word_b: str) -> float:
    ja = to_phonetic_jamo(word_a)
    jb = to_phonetic_jamo(word_b)
    if not ja and not jb:
        return 0.0
    dist = _weighted_phonetic_distance(ja, jb)
    return round(dist / max(len(ja), len(jb), 1), 3)


def extract_error_pairs(hyp_text: str, ref_text: str) -> list[dict[str, Any]]:
    """오인식 어절과 정답 어절을 정렬해 발음 거리 기반 오인식 후보 쌍을 추출한다."""
    h_words = normalize_ko_text(hyp_text, strip_spaces=False).split()
    r_words = normalize_ko_text(ref_text, strip_spaces=False).split()
    if not h_words or not r_words:
        return []

    matcher = difflib.SequenceMatcher(a=h_words, b=r_words, autojunk=False)
    pairs: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace":
            continue
        # 1:1 또는 2어절 -> 1어절 붙어/띄어 발음 변형만 추출
        if (i2 - i1) <= 2 and (j2 - j1) <= 2:
            w_tok = " ".join(h_words[i1:i2]).strip()
            r_tok = " ".join(r_words[j1:j2]).strip()
            w_ns = w_tok.replace(" ", "")
            r_ns = r_tok.replace(" ", "")
            if not w_ns or not r_ns or w_ns == r_ns:
                continue
            pdist = normalized_phonetic_distance(w_ns, r_ns)
            if pdist <= 0.45:
                pairs.append(
                    {
                        "wrong": w_tok,
                        "right": r_tok,
                        "phonetic_dist": pdist,
                    }
                )
    return pairs


def analyze_utterance(
    dataset_key: str,
    sample_id: str,
    domain_tag: str,
    ref_text: str,
    raw_hyp: str,
    post_hyp: str,
) -> dict[str, Any]:
    raw_m = compute_cer_metrics(ref_text, raw_hyp)
    post_m = compute_cer_metrics(ref_text, post_hyp)

    changed = normalize_ko_text(raw_hyp, False) != normalize_ko_text(post_hyp, False)
    improved = post_m["err_nospace"] < raw_m["err_nospace"] or (
        post_m["err_nospace"] == raw_m["err_nospace"] and post_m["err_spaced"] < raw_m["err_spaced"]
    )
    regressed = post_m["err_nospace"] > raw_m["err_nospace"] or (
        post_m["err_nospace"] == raw_m["err_nospace"] and post_m["err_spaced"] > raw_m["err_spaced"]
    )

    mismatches = extract_error_pairs(post_hyp, ref_text)
    return {
        "dataset_key": dataset_key,
        "sample_id": sample_id,
        "domain_tag": domain_tag,
        "ref_text": ref_text,
        "raw_hyp": raw_hyp,
        "post_hyp": post_hyp,
        "changed": changed,
        "improved": improved,
        "regressed": regressed,
        "spacing_only_raw": bool(raw_m["err_nospace"] == 0 and raw_m["err_spaced"] > 0),
        "raw_err_ns": raw_m["err_nospace"],
        "post_err_ns": post_m["err_nospace"],
        "ref_chars_ns": raw_m["ref_chars_nospace"],
        "raw_err_sp": raw_m["err_spaced"],
        "post_err_sp": post_m["err_spaced"],
        "ref_chars_sp": raw_m["ref_chars_spaced"],
        "raw_cer_ns": raw_m["cer_nospace"],
        "post_cer_ns": post_m["cer_nospace"],
        "mismatches": mismatches,
    }


def propose_and_verify_safe_candidates(
    utterance_results: list[dict[str, Any]],
    glossary_path: str,
    max_candidates: int = 25,
) -> list[dict[str, Any]]:
    """오인식 빈도 + 발음 유사도를 집계한 뒤 전체 문장 시뮬레이션으로 오교정 0건 후보만 선별한다."""
    bundle = load_glossary_bundle(glossary_path)
    existing_wrongs = {w for w, _ in bundle.exact_rules}
    protected_targets = {t.replace(" ", "") for t in bundle.keep_terms}
    for _, r in bundle.exact_rules:
        protected_targets.add(r.replace(" ", ""))
    for rules in bundle.domain_exact_rules.values():
        for w, r in rules:
            existing_wrongs.update([w])
            protected_targets.add(r.replace(" ", ""))

    freq: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "min_pdist": 1.0, "examples": [], "datasets": set()}
    )

    for u in utterance_results:
        for mm in u.get("mismatches") or []:
            w = mm["wrong"]
            r = mm["right"]
            w_ns = w.replace(" ", "")
            r_ns = r.replace(" ", "")
            if len(w_ns) < 2 or len(r_ns) < 2 or w in existing_wrongs:
                continue
            if w_ns in _KO_SINGLE_CHAR_STOPWORDS or w_ns in _PHONETIC_STOPWORDS:
                continue
            # 이미 사전에 등록된 정답 표기를 거꾸로 덮어쓰는 후보 차단
            if any(pt in w_ns for pt in protected_targets if len(pt) >= 3):
                continue
            slot = freq[(w, r)]
            slot["count"] += 1
            slot["min_pdist"] = min(slot["min_pdist"], float(mm["phonetic_dist"]))
            slot["datasets"].add(u["dataset_key"])
            if len(slot["examples"]) < 2:
                slot["examples"].append(f"{u['post_hyp'][:45]} -> {u['ref_text'][:45]}")

    ranked = sorted(
        freq.items(),
        key=lambda kv: (-kv[1]["count"], kv[1]["min_pdist"]),
    )[:60]

    verified: list[dict[str, Any]] = []
    for (wrong, right), meta in ranked:
        if meta["count"] < 2 and meta["min_pdist"] > 0.25:
            continue
        # 전체 데이터셋 대상 무회귀(Zero-Regression) 시뮬레이션
        improved_hits = 0
        regression_hits = 0
        net_err_delta = 0

        for u in utterance_results:
            base_hyp = u["post_hyp"]
            if wrong not in normalize_ko_text(base_hyp, False) and wrong not in base_hyp:
                continue
            sim_hyp = apply_exact_glossary_rules(base_hyp, [(wrong, right)])
            if sim_hyp == base_hyp:
                continue
            before_err = compute_cer_metrics(u["ref_text"], base_hyp)["err_nospace"]
            after_err = compute_cer_metrics(u["ref_text"], sim_hyp)["err_nospace"]
            delta = int(before_err) - int(after_err)
            net_err_delta += delta
            if delta > 0:
                improved_hits += 1
            elif delta < 0:
                regression_hits += 1

        # 2회 이상 반복 출현 + 오교정 0건일 때만 자동 등록 가능 안전 후보로 승격
        safe_ok = regression_hits == 0 and improved_hits >= 2 and net_err_delta >= 2
        verified.append(
            {
                "wrong": wrong,
                "right": right,
                "count": meta["count"],
                "phonetic_dist": meta["min_pdist"],
                "improved_hits": improved_hits,
                "regression_hits": regression_hits,
                "net_err_reduced": net_err_delta,
                "safe_to_auto_apply": safe_ok,
                "datasets": sorted(meta["datasets"]),
                "examples": meta["examples"],
            }
        )

    verified.sort(key=lambda c: (not c["safe_to_auto_apply"], -c["net_err_reduced"], -c["count"]))
    return verified[:max_candidates]
