import re
from dataclasses import dataclass

from .glossary import detect_active_domains, load_glossary_bundle, split_speaker_prefix
from .spacing import fix_token_boundary_spacing


@dataclass
class ExportChunk:
    chunk_index: int
    expected_ids: list[int]
    prompt_text: str


@dataclass
class ValidationResult:
    ok: bool
    parsed_map: dict[int, str]
    missing_ids: list[int]
    extra_ids: list[int]
    duplicate_ids: list[int]
    bad_lines: list[tuple[int, str]]
    suspicious_ids: list[int]
    error_summary: str


def build_export_chunks(
    segments: list[dict],
    prompt_header: str,
    glossary_path: str,
    chunk_size: int = 80,
    prev_ctx_count: int = 3,
) -> list[ExportChunk]:
    """타임스탬프를 제외한 [번호] 대사 청크와 동적 필터링 용어 사전을 묶어 내보낸다."""
    bundle = load_glossary_bundle(glossary_path)
    chunks: list[ExportChunk] = []
    if not segments:
        return chunks

    is_multi = any(bool(s.get("speaker_label")) for s in segments)
    clean_bodies: list[tuple[int, str]] = []
    for seg in segments:
        seq_id = int(seg["seq_index"])
        raw_txt = str(seg.get("edited_text") or seg.get("text") or "")
        _, body = split_speaker_prefix(raw_txt, is_multi)
        clean_bodies.append((seq_id, body))

    full_body = "\n".join(b for _, b in clean_bodies)
    active_domains = detect_active_domains(full_body, bundle.domain_anchors)
    ctx_rules = list(bundle.context_rules)
    keep_terms = list(bundle.keep_terms)
    for dom in sorted(active_domains):
        for term in bundle.phonetic_targets.get(dom, []):
            if term not in keep_terms:
                keep_terms.append(term)

    for idx, start in enumerate(range(0, len(clean_bodies), chunk_size), start=1):
        target = clean_bodies[start : start + chunk_size]
        expected_ids = [seq_id for seq_id, _ in target]
        ctx_slice = [txt for _, txt in clean_bodies[max(0, start - prev_ctx_count) : start]]
        combined_text = "\n".join(ctx_slice + [txt for _, txt in target])

        matched_ctx: list[tuple[str, str]] = []
        matched_rights: list[str] = []
        for w, r in ctx_rules:
            if w in combined_text:
                matched_ctx.append((w, r))
                matched_rights.append(r)

        check_text = combined_text + ("\n" + "\n".join(matched_rights) if matched_rights else "")
        matched_keep = [t for t in keep_terms if t in check_text]

        parts = [prompt_header.strip()]
        if matched_ctx or matched_keep:
            g_lines = ["[참고 용어 사전 (최우선 적용)]"]
            g_lines.extend(f"- {w} (문맥상 오인식이면 {r})" for w, r in matched_ctx)
            if matched_keep:
                g_lines.append("- 표기 유지: " + ", ".join(matched_keep))
            parts.append("\n".join(g_lines))

        if ctx_slice:
            parts.append("[참고용 이전 문맥 (출력에 포함 금지)]\n" + "\n".join(ctx_slice))

        parts.append(
            f"[교정 대상 — 반드시 [{expected_ids[0]}]~[{expected_ids[-1]}] 총 {len(expected_ids)}줄을 번호 생략 없이 출력]\n"
            + "\n".join(f"[{seq_id}] {body}" for seq_id, body in target)
        )
        chunks.append(ExportChunk(chunk_index=idx, expected_ids=expected_ids, prompt_text="\n\n".join(parts)))
    return chunks


def validate_and_parse_response(
    raw_response: str,
    expected_ids: list[int],
    original_map: dict[int, str],
) -> ValidationResult:
    """외부 AI 응답의 번호 일치·누락·중복·기호 유출·길이 이상을 엄격 검증한다."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_response or "", flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\r?\n?", "", cleaned)
    cleaned = re.sub(r"\r?\n?```\s*$", "", cleaned).strip()

    parsed_map: dict[int, str] = {}
    duplicate_ids: list[int] = []
    bad_lines: list[tuple[int, str]] = []

    for line_no, raw_line in enumerate(cleaned.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^\[(\d+)\]\s*(.+)$", line)
        if not m:
            bad_lines.append((line_no, line))
            continue
        seg_id = int(m.group(1))
        body = m.group(2).strip()
        if seg_id in parsed_map:
            duplicate_ids.append(seg_id)
            continue
        orig = original_map.get(seg_id, "")
        if ("?>" in body and "?>" not in orig) or ("->" in body and "->" not in orig):
            bad_lines.append((line_no, f"사전 기호 유출: {line}"))
            continue
        parsed_map[seg_id] = fix_token_boundary_spacing(body, original_text=orig)

    exp_set = set(expected_ids)
    par_set = set(parsed_map.keys())
    missing_ids = [i for i in expected_ids if i not in par_set]
    extra_ids = sorted(par_set - exp_set)

    suspicious_ids: list[int] = []
    for i in expected_ids:
        if i in parsed_map and i in original_map:
            orig_len = max(1, len(original_map[i]))
            new_len = len(parsed_map[i])
            if new_len < orig_len * 0.35 or new_len > orig_len * 2.5:
                suspicious_ids.append(i)

    ok = not (missing_ids or extra_ids or duplicate_ids or bad_lines)
    errs: list[str] = []
    if missing_ids:
        errs.append(f"누락 {len(missing_ids)}줄: {missing_ids[:5]}")
    if extra_ids:
        errs.append(f"범위 외: {extra_ids[:5]}")
    if duplicate_ids:
        errs.append(f"중복: {duplicate_ids[:5]}")
    if bad_lines:
        errs.append(f"형식 오류 {len(bad_lines)}줄")

    summary = " / ".join(errs) if errs else "검증 통과"
    if ok and suspicious_ids:
        summary = f"검증 통과 (길이 급변 주의 {len(suspicious_ids)}줄)"

    return ValidationResult(
        ok=ok,
        parsed_map=parsed_map,
        missing_ids=missing_ids,
        extra_ids=extra_ids,
        duplicate_ids=duplicate_ids,
        bad_lines=bad_lines,
        suspicious_ids=suspicious_ids,
        error_summary=summary,
    )


def build_retry_prompt(missing_ids: list[int], original_map: dict[int, str]) -> str:
    if not missing_ids or not original_map:
        return ""
    all_ids = sorted(original_map.keys())
    lo = max(all_ids[0], min(missing_ids) - 2)
    hi = min(all_ids[-1], max(missing_ids) + 2)
    lines = [f"[{i}] {original_map[i]}" for i in range(lo, hi + 1) if i in original_map]
    id_tags = ", ".join(f"[{i}]" for i in missing_ids[:10])
    return (
        f"방금 응답에서 번호 {id_tags} 구간이 누락되었거나 형식이 어긋났습니다.\n"
        f"아래 [{lo}]~[{hi}] 구간만 반드시 누락 없이 [번호] 대사 형식으로 다시 출력해 주세요.\n\n"
        + "\n".join(lines)
    )
