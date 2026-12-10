import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from ..core.config import DEFAULT_GLOSSARY_PATH, DEFAULT_MODEL_ID, DEFAULT_STT_DAEMON_URL, load_settings
from ..core.logger import app_logger
from ..postprocess.glossary import append_glossary_rule, apply_simple_glossary_postprocess
from ..stt.client import SttDaemonClient
from .datasets_loader import (
    DATASET_SPECS,
    EVAL_REPORTS_DIR,
    EvalSample,
    SttResultCache,
    decode_audio_to_16k,
    ensure_eval_dirs,
    fetch_dataset_samples,
    load_eval_state,
    save_eval_state,
)
from .metrics import analyze_utterance, propose_and_verify_safe_candidates

LATEST_REPORT_JSON = EVAL_REPORTS_DIR / "latest_report.json"
LATEST_REPORT_MD = EVAL_REPORTS_DIR / "latest_report.md"


class AutoEvalRunner:
    """공개 게임·구어체 데이터셋 + 내 골든셋 기반 자동 성능 평가 및 무오탐 사전 개선기."""

    def __init__(self, stt_daemon_url: str = DEFAULT_STT_DAEMON_URL):
        self.stt_client = SttDaemonClient(stt_daemon_url, client_id="voice_subtitle_eval")
        self.cache = SttResultCache()

    def run(
        self,
        datasets: list[str] | None = None,
        samples_per_dataset: int = 25,
        auto_advance: bool = False,
        auto_apply_safe: bool = False,
        cache_only: bool = False,
        glossary_path: str | None = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        ensure_eval_dirs()
        cfg = load_settings()
        eff_glossary = glossary_path or str(cfg.get("glossaryPath") or DEFAULT_GLOSSARY_PATH)
        selected_datasets = datasets or ["wildbench_creator", "ksponspeech_talk", "my_golden"]
        state = load_eval_state()
        offsets = state.setdefault("offsets", {})

        active_model = str(cfg.get("selectedModel") or DEFAULT_MODEL_ID)
        needs_gpu = (not cache_only) and any(
            DATASET_SPECS.get(dk, {}).get("kind") == "hf_audio" for dk in selected_datasets
        )

        # 필요한 샘플 메타 수집 (이미 캐시된 샘플만 있으면 데몬 호출 생략 가능)
        all_samples_by_ds: dict[str, list[EvalSample]] = {}
        for dk in selected_datasets:
            if progress_cb:
                progress_cb(f"{DATASET_SPECS.get(dk, {}).get('label', dk)} 샘플 준비 중...")
            off = int(offsets.get(dk, 0))
            samples = fetch_dataset_samples(
                dk,
                count=samples_per_dataset,
                offset=off,
                download_audio=not cache_only,
            )
            all_samples_by_ds[dk] = samples

        # 캐시에 없는 오디오 샘플이 있을 때만 공유 STT 데몬에 연결
        if needs_gpu:
            health = self.stt_client.health(timeout=1.5)
            if health and health.get("modelId"):
                active_model = str(health["modelId"])
            uncached_exist = any(
                s.cached_raw_stt is None and s.audio_path is not None and self.cache.get(dk, s.sample_id, active_model) is None
                for dk, slist in all_samples_by_ds.items()
                for s in slist
            )
            if uncached_exist:
                if progress_cb:
                    progress_cb("공유 STT 데몬 연결 중...")
                h = self.stt_client.ensure_running(wait_ready_sec=120.0)
                active_model = str(h.get("modelId") or active_model)

        # 1단계: Raw STT 텍스트 확보 (캐시 또는 GPU 추론)
        utterance_inputs: list[tuple[EvalSample, str]] = []
        for dk, slist in all_samples_by_ds.items():
            for idx, sample in enumerate(slist, start=1):
                if sample.cached_raw_stt is not None:
                    raw_hyp = sample.cached_raw_stt
                else:
                    cached_txt = self.cache.get(dk, sample.sample_id, active_model)
                    if cached_txt is not None:
                        raw_hyp = cached_txt
                    elif cache_only or sample.audio_path is None or not sample.audio_path.exists():
                        continue
                    else:
                        if progress_cb:
                            progress_cb(f"{DATASET_SPECS[dk]['label']} 음성 인식 ({idx}/{len(slist)})")
                        wav_np = decode_audio_to_16k(sample.audio_path)
                        res = self.stt_client.transcribe_chunk(
                            wav_np,
                            language="ko",
                            transcript_mode="clean",
                            return_alignment=False,
                        )
                        raw_hyp = str(res.get("text") or "").strip()
                        self.cache.set(dk, sample.sample_id, active_model, raw_hyp)
                utterance_inputs.append((sample, raw_hyp))

        self.cache.save()
        if needs_gpu:
            self.stt_client.unregister()

        # 2단계: 그룹 단위로 5계층 치환 엔진 실행 (실전 녹음처럼 그룹별 도메인 자동 감지!)
        if progress_cb:
            progress_cb("5계층 자동 치환 엔진 적용 및 정확도 채점 중...")
        grouped: dict[str, list[tuple[EvalSample, str]]] = {}
        for sample, raw_hyp in utterance_inputs:
            grouped.setdefault(sample.group_key, []).append((sample, raw_hyp))

        utterance_results: list[dict[str, Any]] = []
        for grp_key, items in grouped.items():
            seg_tuples = [(float(i), float(i + 1), raw_t) for i, (_, raw_t) in enumerate(items)]
            post_tuples, _ = apply_simple_glossary_postprocess(
                seg_tuples,
                eff_glossary,
                is_multi_track=False,
                enable_phonetic=True,
            )
            for idx, (sample, raw_t) in enumerate(items):
                post_t = post_tuples[idx][2]
                utterance_results.append(
                    analyze_utterance(
                        dataset_key=sample.dataset_key,
                        sample_id=sample.sample_id,
                        domain_tag=sample.domain_tag,
                        ref_text=sample.ref_text,
                        raw_hyp=raw_t,
                        post_hyp=post_t,
                    )
                )

        # 3단계: 데이터셋별 & 전체 통계 + 무오탐 신규 후보 검증
        per_dataset: dict[str, dict[str, Any]] = {}
        for dk in selected_datasets:
            rows = [u for u in utterance_results if u["dataset_key"] == dk]
            per_dataset[dk] = self._summarize_rows(rows, DATASET_SPECS.get(dk, {}).get("label", dk))

        overall = self._summarize_rows(utterance_results, "전체 합계")
        candidates = propose_and_verify_safe_candidates(utterance_results, eff_glossary)
        regressed_list = [u for u in utterance_results if u["regressed"]][:20]
        improved_examples = [u for u in utterance_results if u["improved"]][:15]

        applied_rules: list[dict[str, Any]] = []
        if auto_apply_safe:
            safe_cands = [c for c in candidates if c["safe_to_auto_apply"]]
            if safe_cands:
                g_file = Path(eff_glossary)
                if g_file.exists():
                    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
                    shutil.copyfile(g_file, EVAL_REPORTS_DIR / f"glossary_backup_{ts_tag}.txt")
                for c in safe_cands:
                    ok, _ = append_glossary_rule(eff_glossary, c["wrong"], c["right"], kind="exact")
                    if ok:
                        applied_rules.append({"wrong": c["wrong"], "right": c["right"]})

        if auto_advance and not cache_only:
            for dk in selected_datasets:
                if DATASET_SPECS.get(dk, {}).get("kind") == "hf_audio":
                    got = len([u for u in utterance_results if u["dataset_key"] == dk])
                    if got > 0:
                        offsets[dk] = int(offsets.get(dk, 0)) + got
            save_eval_state(state)

        report = {
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "model_id": active_model,
            "datasets": selected_datasets,
            "offsets": offsets,
            "overall": overall,
            "per_dataset": per_dataset,
            "candidates": candidates,
            "auto_applied_rules": applied_rules,
            "regressed_samples": [
                {
                    "dataset_key": u["dataset_key"],
                    "sample_id": u["sample_id"],
                    "ref_text": u["ref_text"],
                    "raw_hyp": u["raw_hyp"],
                    "post_hyp": u["post_hyp"],
                }
                for u in regressed_list
            ],
            "improved_examples": [
                {
                    "dataset_key": u["dataset_key"],
                    "sample_id": u["sample_id"],
                    "ref_text": u["ref_text"],
                    "raw_hyp": u["raw_hyp"],
                    "post_hyp": u["post_hyp"],
                }
                for u in improved_examples
            ],
        }

        LATEST_REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        md_text = self._render_markdown(report)
        LATEST_REPORT_MD.write_text(md_text, encoding="utf-8")
        hist_name = datetime.now().strftime("report_%Y%m%d_%H%M%S.json")
        (EVAL_REPORTS_DIR / "history" / hist_name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return report

    @staticmethod
    def _summarize_rows(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        if not rows:
            return {
                "label": label,
                "count": 0,
                "raw_cer_nospace_pct": 0.0,
                "post_cer_nospace_pct": 0.0,
                "raw_cer_spaced_pct": 0.0,
                "post_cer_spaced_pct": 0.0,
                "improved_count": 0,
                "regressed_count": 0,
                "changed_count": 0,
                "spacing_only_count": 0,
            }
        tot_ref_ns = max(1, sum(int(r["ref_chars_ns"]) for r in rows))
        tot_ref_sp = max(1, sum(int(r["ref_chars_sp"]) for r in rows))
        raw_err_ns = sum(int(r["raw_err_ns"]) for r in rows)
        post_err_ns = sum(int(r["post_err_ns"]) for r in rows)
        raw_err_sp = sum(int(r["raw_err_sp"]) for r in rows)
        post_err_sp = sum(int(r["post_err_sp"]) for r in rows)

        return {
            "label": label,
            "count": len(rows),
            "raw_cer_nospace_pct": round((raw_err_ns / tot_ref_ns) * 100.0, 2),
            "post_cer_nospace_pct": round((post_err_ns / tot_ref_ns) * 100.0, 2),
            "raw_cer_spaced_pct": round((raw_err_sp / tot_ref_sp) * 100.0, 2),
            "post_cer_spaced_pct": round((post_err_sp / tot_ref_sp) * 100.0, 2),
            "improved_count": sum(1 for r in rows if r["improved"]),
            "regressed_count": sum(1 for r in rows if r["regressed"]),
            "changed_count": sum(1 for r in rows if r["changed"]),
            "spacing_only_count": sum(1 for r in rows if r["spacing_only_raw"]),
        }

    @staticmethod
    def _render_markdown(report: dict[str, Any]) -> str:
        ov = report["overall"]
        lines = [
            f"# VoiceSubtitleAI 자동 평가 리포트 ({report['generated_at']})",
            "",
            f"- 모델: `{report['model_id']}`",
            f"- 전체 문장 수: {ov['count']}개",
            f"- 공백 제외 오류율(CER): {ov['raw_cer_nospace_pct']}% -> **{ov['post_cer_nospace_pct']}%**",
            f"- 공백 포함 오류율(CER): {ov['raw_cer_spaced_pct']}% -> **{ov['post_cer_spaced_pct']}%**",
            f"- 개선된 문장: {ov['improved_count']}개 / 오교정 경고: {ov['regressed_count']}개",
            "",
            "## 데이터셋별 결과",
            "",
            "| 데이터셋 | 문장 수 | 원본 오류율 | 치환 후 오류율 | 개선 | 오교정 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for dk, st in report["per_dataset"].items():
            lines.append(
                f"| {st['label']} | {st['count']} | {st['raw_cer_nospace_pct']}% | "
                f"{st['post_cer_nospace_pct']}% | {st['improved_count']} | {st['regressed_count']} |"
            )

        lines.extend(["", "## 검증된 신규 치환 후보"])
        safe = [c for c in report["candidates"] if c["safe_to_auto_apply"]]
        if not safe:
            lines.append("- 오교정 0건 기준을 통과한 새 후보가 아직 없습니다.")
        else:
            for c in safe:
                lines.append(
                    f"- `{c['wrong']} -> {c['right']}` (오류 {c['net_err_reduced']}자 감소, 출현 {c['count']}회, 오교정 0건)"
                )
        return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="VoiceSubtitleAI 맞춤형 공개·골든 데이터셋 자동 평가")
    parser.add_argument("--datasets", default="wildbench_creator,ksponspeech_talk,my_golden")
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--auto-advance", action="store_true")
    parser.add_argument("--auto-apply-safe", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    runner = AutoEvalRunner()
    report = runner.run(
        datasets=ds_list,
        samples_per_dataset=args.samples,
        auto_advance=args.auto_advance,
        auto_apply_safe=args.auto_apply_safe,
        cache_only=args.cache_only,
        progress_cb=lambda msg: app_logger.info(f"[AutoEval] {msg}"),
    )
    print(json.dumps({"overall": report["overall"], "per_dataset": report["per_dataset"], "safe_candidates": len([c for c in report["candidates"] if c["safe_to_auto_apply"]])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
