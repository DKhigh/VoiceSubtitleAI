import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from ..core.config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL, DEFAULT_POST_PROCESS_PROMPT, DEFAULT_TITLE_PROMPT, sanitize_output_stem
from ..core.logger import app_logger
from .glossary import (
    apply_simple_glossary_postprocess,
    detect_active_domains,
    load_glossary_bundle,
    split_speaker_prefix,
)
from .spacing import fix_token_boundary_spacing


def list_local_ollama_manifest_models() -> list[str]:
    models_root_candidates = []
    env_models = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_models:
        models_root_candidates.append(Path(env_models))
    models_root_candidates.append(Path.home() / ".ollama" / "models")

    found_names: list[str] = []
    seen: set[str] = set()
    for models_root in models_root_candidates:
        manifests_dir = models_root / "manifests"
        if not manifests_dir.exists() or not manifests_dir.is_dir():
            continue
        try:
            for file_path in manifests_dir.rglob("*"):
                if not file_path.is_file():
                    continue
                rel_parts = file_path.relative_to(manifests_dir).parts
                if len(rel_parts) >= 3:
                    tag_name = rel_parts[-1]
                    model_name = rel_parts[-2]
                    namespace_name = rel_parts[-3]
                    if len(rel_parts) == 3 and rel_parts[0] == "registry.ollama.ai":
                        full_name = f"{model_name}:{tag_name}"
                    elif namespace_name == "library":
                        full_name = f"{model_name}:{tag_name}"
                    else:
                        full_name = f"{namespace_name}/{model_name}:{tag_name}"
                    if full_name not in seen:
                        seen.add(full_name)
                        found_names.append(full_name)
        except Exception:
            pass
    return found_names


def fetch_installed_ollama_models(ollama_url: str = DEFAULT_OLLAMA_URL) -> tuple[bool, list[str], str]:
    base_url = str(ollama_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=3.0)
        resp.raise_for_status()
        payload = resp.json()
        models = payload.get("models") or []
        names = [str(item.get("name", "")).strip() for item in models if str(item.get("name", "")).strip()]
        if names:
            return True, names, f"Ollama 연결됨 · 설치된 모델 {len(names)}개 확인"
        local_names = list_local_ollama_manifest_models()
        if local_names:
            return True, local_names, f"Ollama 연결됨 · 로컬 매니페스트 모델 {len(local_names)}개"
        return True, [], "Ollama 연결됨 · 설치된 모델이 없습니다."
    except Exception as exc:
        local_names = list_local_ollama_manifest_models()
        if local_names:
            return False, local_names, f"Ollama 미연결 · 로컬 매니페스트 {len(local_names)}개"
        return False, [], f"Ollama 연결 안 됨 ({exc})"


def check_ollama_ready(ollama_url: str, model_name: str) -> tuple[bool, str]:
    base_url = str(ollama_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    target = str(model_name or DEFAULT_OLLAMA_MODEL).strip()
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=3.5)
        resp.raise_for_status()
        names = [str(m.get("name", "")).strip() for m in (resp.json().get("models") or [])]
        if target in names:
            return True, f"Ollama 연결 확인 완료 ({target})"
        target_base = target.split(":")[0]
        if any(n == target or n.split(":")[0] == target_base for n in names):
            return True, f"Ollama 연결 확인 완료 ({target})"
        return False, f"Ollama에 '{target}' 모델이 설치되어 있지 않습니다."
    except Exception as exc:
        return False, f"Ollama 서버({base_url})에 연결할 수 없습니다: {exc}"


def call_ollama_chat(
    ollama_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    keep_alive: int | None = None,
    timeout_sec: float = 120.0,
) -> str:
    base_url = str(ollama_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    payload: dict[str, Any] = {
        "model": str(model_name or DEFAULT_OLLAMA_MODEL).strip(),
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.1},
    }
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=timeout_sec)
    resp.raise_for_status()
    data = resp.json()
    return str(((data.get("message") or {}).get("content")) or "").strip()


def unload_ollama_model(ollama_url: str, model_name: str):
    base_url = str(ollama_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    try:
        requests.post(
            f"{base_url}/api/chat",
            json={"model": str(model_name).strip(), "messages": [], "stream": False, "keep_alive": 0},
            timeout=5.0,
        )
    except Exception:
        pass


def parse_postprocess_response(response_text: str, expected_ids: list[int]) -> dict[int, str] | None:
    if not response_text or not expected_ids:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\r?\n?", "", cleaned)
    cleaned = re.sub(r"\r?\n?```\s*$", "", cleaned).strip()

    parsed_map: dict[int, str] = {}
    for line in cleaned.splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^\[(\d+)\]\s*(.+)$", s)
        if not m:
            continue
        num = int(m.group(1))
        body = m.group(2).strip()
        if num in parsed_map:
            return None
        parsed_map[num] = body

    if len(parsed_map) != len(expected_ids):
        return None
    if list(parsed_map.keys()) != list(expected_ids):
        return None
    return parsed_map


def build_postprocess_messages(
    system_prompt: str,
    glossary_entries: tuple,
    prev_context_lines: list[str],
    target_items: list[tuple[int, str]],
) -> list[dict[str, str]]:
    clean_sys = str(system_prompt or DEFAULT_POST_PROCESS_PROMPT).strip() or DEFAULT_POST_PROCESS_PROMPT
    _, context_rules, keep_terms = glossary_entries
    chunk_text = "\n".join(list(prev_context_lines or []) + [txt for _, txt in target_items])

    relevant_ctx = []
    matched_rights = []
    for wrong, right in context_rules:
        if wrong in chunk_text:
            relevant_ctx.append(f"· {wrong} (문맥상 오인식이면 {right})")
            matched_rights.append(right)

    check_text = chunk_text + ("\n" + "\n".join(matched_rights) if matched_rights else "")
    relevant_keep = [t for t in keep_terms if t in check_text]

    user_parts: list[str] = []
    glossary_sections: list[str] = []
    if relevant_ctx:
        glossary_sections.append("\n".join(relevant_ctx))
    if relevant_keep:
        glossary_sections.append("- 표기 유지: " + ", ".join(relevant_keep))
    if glossary_sections:
        user_parts.append("[용어 사전 (최우선 적용)]\n" + "\n".join(glossary_sections))

    if prev_context_lines:
        user_parts.append("[참고용 이전 문맥 (출력에 포함하지 말 것)]\n" + "\n".join(prev_context_lines))

    user_parts.append("[교정 대상]\n" + "\n".join(f"[{n}] {t}" for n, t in target_items))
    return [
        {"role": "system", "content": clean_sys},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def generate_title_with_ollama(
    segments: list[tuple[float, float, str]],
    ollama_url: str,
    ollama_model: str,
    title_prompt_text: str | None = None,
    keep_alive: int = 0,
) -> str:
    clean_sys = str(title_prompt_text or DEFAULT_TITLE_PROMPT).strip() or DEFAULT_TITLE_PROMPT
    clean_lines: list[str] = []
    for _, _, raw_text in segments:
        _, body = split_speaker_prefix(raw_text, True)
        cb = str(body or "").strip()
        if not cb or (len(cb) >= 60 and len(set(cb)) <= 6):
            continue
        clean_lines.append(cb)

    if not clean_lines:
        if keep_alive == 0:
            unload_ollama_model(ollama_url, ollama_model)
        return ""

    total = len(clean_lines)
    mid_start = max(0, (total // 2) - 7)
    indices = list(range(min(15, total))) + list(range(mid_start, min(total, mid_start + 15))) + list(range(max(0, total - 15), total))
    seen: set[int] = set()
    sampled: list[str] = []
    acc_len = 0
    for idx in indices:
        if idx in seen:
            continue
        seen.add(idx)
        ln = clean_lines[idx]
        if acc_len + len(ln) + 1 > 1500 and sampled:
            break
        sampled.append(ln)
        acc_len += len(ln) + 1

    messages = [
        {"role": "system", "content": clean_sys},
        {"role": "user", "content": f"[대화 내용 발췌]\n{chr(10).join(sampled)}\n\n[출력 파일 제목]"},
    ]
    try:
        raw_reply = call_ollama_chat(ollama_url, ollama_model, messages, keep_alive=keep_alive, timeout_sec=60.0)
        cleaned = re.sub(r"<think>.*?</think>", "", raw_reply, flags=re.DOTALL).strip()
        first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
        first_line = re.sub(r"^(?:출력\s*파일\s*제목|파일\s*제목|제목)\s*[:：-]\s*", "", first_line)
        return sanitize_output_stem(first_line.replace(",", " "), fallback_stem="", max_len=40)
    except Exception as exc:
        app_logger.warning(f"AI 제목 생성 실패: {exc}")
        if keep_alive == 0:
            unload_ollama_model(ollama_url, ollama_model)
        return ""


def postprocess_segments_with_ollama(
    segments: list[tuple[float, float, str]],
    ollama_url: str,
    ollama_model: str,
    glossary_path: str,
    system_prompt: str,
    is_multi_track: bool = False,
    unload_after: bool = True,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> tuple[list[tuple[float, float, str]], str]:
    if not segments:
        return list(segments), "후처리할 자막이 없습니다."

    ready, ready_msg = check_ollama_ready(ollama_url, ollama_model)
    if not ready:
        return list(segments), ready_msg

    bundle = load_glossary_bundle(glossary_path)
    pre_segments, _ = apply_simple_glossary_postprocess(
        segments,
        glossary_path,
        is_multi_track=is_multi_track,
        enable_phonetic=True,
    )
    full_body = "\n".join(split_speaker_prefix(txt, is_multi_track)[1] for _, _, txt in pre_segments)
    active_domains = detect_active_domains(full_body, bundle.domain_anchors)
    keep_terms = list(bundle.keep_terms)
    for dom in sorted(active_domains):
        for term in bundle.phonetic_targets.get(dom, []):
            if term not in keep_terms:
                keep_terms.append(term)
    glossary_tuple = (bundle.exact_rules, bundle.context_rules, keep_terms)

    chunk_size = 18
    prev_ctx_count = 5
    final_segments: list[tuple[float, float, str]] = []
    fallback_chunks = 0
    total_chunks = (len(pre_segments) + chunk_size - 1) // chunk_size

    for chunk_idx, start_idx in enumerate(range(0, len(pre_segments), chunk_size)):
        end_idx = min(start_idx + chunk_size, len(pre_segments))
        chunk_slice = pre_segments[start_idx:end_idx]

        if progress_cb:
            progress_cb(chunk_idx + 1, total_chunks)

        prev_lines: list[str] = []
        if final_segments:
            for _, _, prev_seg in final_segments[-prev_ctx_count:]:
                _, pb = split_speaker_prefix(prev_seg, is_multi_track)
                prev_lines.append(pb)

        target_items: list[tuple[int, str]] = []
        prefixes: list[str] = []
        raw_bodies: list[str] = []
        pre_bodies: list[str] = []

        for offset, (_, _, pre_seg_text) in enumerate(chunk_slice):
            prefix, pre_body = split_speaker_prefix(pre_seg_text, is_multi_track)
            _, orig_raw_body = split_speaker_prefix(segments[start_idx + offset][2], is_multi_track)
            prefixes.append(prefix)
            raw_bodies.append(orig_raw_body)
            pre_bodies.append(pre_body)
            target_items.append((start_idx + offset + 1, pre_body))

        expected_ids = [n for n, _ in target_items]
        keep_alive_val = 0 if (unload_after and end_idx == len(pre_segments)) else None
        messages = build_postprocess_messages(system_prompt, glossary_tuple, prev_lines, target_items)

        parsed_map = None
        try:
            reply = call_ollama_chat(ollama_url, ollama_model, messages, keep_alive=keep_alive_val)
            parsed_map = parse_postprocess_response(reply, expected_ids)
        except Exception as exc:
            app_logger.warning(f"Ollama 청크 {chunk_idx + 1} 실패(원본 복구): {exc}")
            if end_idx == len(pre_segments) and unload_after:
                unload_ollama_model(ollama_url, ollama_model)

        if parsed_map is None:
            fallback_chunks += 1
            for local_i, (s_t, e_t, _) in enumerate(chunk_slice):
                final_segments.append((s_t, e_t, f"{prefixes[local_i]}{pre_bodies[local_i]}"))
        else:
            for local_i, (s_t, e_t, _) in enumerate(chunk_slice):
                num_id = start_idx + local_i + 1
                corrected = parsed_map.get(num_id, pre_bodies[local_i]).strip() or pre_bodies[local_i]
                if ("?>" in corrected and "?>" not in pre_bodies[local_i]) or (
                    "->" in corrected and "->" not in pre_bodies[local_i]
                ):
                    corrected = pre_bodies[local_i]
                corrected = fix_token_boundary_spacing(corrected, original_text=raw_bodies[local_i])
                final_segments.append((s_t, e_t, f"{prefixes[local_i]}{corrected}"))

    return final_segments, f"Ollama 후처리 완료 ({total_chunks - fallback_chunks}/{total_chunks} 청크 반영)"


def generate_chapters_and_summary(
    segments: list[tuple[float, float, str]],
    ollama_url: str,
    ollama_model: str,
    keep_alive: int = 0,
) -> dict[str, Any]:
    """긴 녹음의 핵심 요약(마크다운)과 챕터 목차를 Ollama로 생성한다."""
    ready, msg = check_ollama_ready(ollama_url, ollama_model)
    if not ready:
        raise RuntimeError(msg)

    lines: list[str] = []
    for s_time, _, text in segments:
        mins = int(s_time) // 60
        secs = int(s_time) % 60
        _, body = split_speaker_prefix(text, True)
        clean = str(body or "").strip()
        if not clean or (len(clean) >= 60 and len(set(clean)) <= 6):
            continue
        lines.append(f"[{mins:02d}:{secs:02d}] {clean}")

    if not lines:
        if keep_alive == 0:
            unload_ollama_model(ollama_url, ollama_model)
        return {"summary_md": "요약할 대화가 없습니다.", "chapters": []}

    # 최대 80줄로 균등 샘플링
    if len(lines) > 80:
        step = len(lines) / 80.0
        sampled = [lines[int(i * step)] for i in range(80)]
    else:
        sampled = lines

    sys_prompt = (
        "너는 한국어 녹음 자막을 읽고 핵심 요약과 시간대별 챕터 목차를 작성하는 편집자다.\n"
        "반드시 아래 JSON 형식으로만 답하라 (설명이나 코드 블록 마크다운 금지):\n"
        '{"summary_md": "- 핵심 내용 1\\n- 핵심 내용 2", "chapters": [{"time": "00:00", "title": "주제 제목"}]}'
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n".join(sampled)},
    ]
    try:
        raw = call_ollama_chat(ollama_url, ollama_model, messages, keep_alive=keep_alive, timeout_sec=120.0)
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\r?\n?", "", cleaned)
        cleaned = re.sub(r"\r?\n?```\s*$", "", cleaned).strip()
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        obj = json.loads(m.group(0) if m else cleaned)
        summary_md = str(obj.get("summary_md") or "").strip()
        chapters_out = []
        for ch in (obj.get("chapters") or []):
            t_str = str(ch.get("time") or "00:00").strip()
            t_match = re.match(r"^(?:(\d+):)?(\d{1,2}):(\d{2})$", t_str)
            if t_match:
                h_v = int(t_match.group(1) or 0)
                m_v = int(t_match.group(2))
                s_v = int(t_match.group(3))
                start_sec = float(h_v * 3600 + m_v * 60 + s_v)
            else:
                start_sec = 0.0
            title_val = str(ch.get("title") or "").strip()
            if title_val:
                chapters_out.append({"start_sec": start_sec, "title": title_val})
        return {"summary_md": summary_md, "chapters": chapters_out}
    except Exception as exc:
        if keep_alive == 0:
            unload_ollama_model(ollama_url, ollama_model)
        raise RuntimeError(f"요약/챕터 생성 결과를 해석하지 못했습니다: {exc}") from exc
