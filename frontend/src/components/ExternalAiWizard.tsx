import React, { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, ClipboardCheck, Copy, RefreshCw, ShieldCheck } from 'lucide-react';
import { api } from '../api';
import { ExportChunk, ValidationResponse } from '../types';

interface Props {
  recordingId: number;
  onApplied: () => void;
}

export const ExternalAiWizard: React.FC<Props> = ({ recordingId, onApplied }) => {
  const [chunkSize, setChunkSize] = useState(80);
  const [chunks, setChunks] = useState<ExportChunk[]>([]);
  const [activeIdx, setActiveIdx] = useState(0);
  const [responseText, setResponseText] = useState('');
  const [validation, setValidation] = useState<ValidationResponse | null>(null);
  const [statusMsg, setStatusMsg] = useState('');
  const [busy, setBusy] = useState(false);

  const loadChunks = async (sz = chunkSize) => {
    setBusy(true);
    try {
      const res = await api.exportExternalAi(recordingId, sz);
      setChunks(res.chunks);
      setActiveIdx(0);
      setResponseText('');
      setValidation(null);
      setStatusMsg('');
    } catch (e: any) {
      setStatusMsg(e.message || '청크 생성 실패');
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    loadChunks(chunkSize);
  }, [recordingId]);

  const currentChunk = chunks[activeIdx] || null;

  const copyPrompt = async () => {
    if (!currentChunk) return;
    await navigator.clipboard.writeText(currentChunk.prompt_text);
    setStatusMsg(`청크 ${currentChunk.chunk_index} 프롬프트와 대사를 복사했어요`);
  };

  const copyRetryPrompt = async () => {
    if (!validation?.retry_prompt) return;
    await navigator.clipboard.writeText(validation.retry_prompt);
    setStatusMsg('누락 구간 재요청 프롬프트를 복사했어요');
  };

  const handleValidate = async () => {
    if (!currentChunk) return;
    setBusy(true);
    try {
      const vr = await api.validateExternalAi(recordingId, currentChunk.expected_ids, responseText);
      setValidation(vr);
      setStatusMsg(vr.error_summary);
    } catch (e: any) {
      setStatusMsg(e.message || '검증 실패');
    } finally {
      setBusy(false);
    }
  };

  const handleApply = async (partial = false) => {
    if (!validation) return;
    const count = Object.keys(validation.parsed_map).length;
    if (count === 0) return;
    setBusy(true);
    try {
      const res = await api.applyExternalAi(recordingId, validation.parsed_map);
      setStatusMsg(
        partial
          ? `정상 매칭된 줄 중 ${res.changedCount}줄을 부분 적용했어요 (나머지는 원문 유지)`
          : `${res.changedCount}줄의 교정을 타임스탬프 오차 없이 반영했어요`,
      );
      onApplied();
    } catch (e: any) {
      setStatusMsg(e.message || '적용 실패');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="scroll-area" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <label>청크 크기(줄)</label>
          <input
            type="number"
            min={20}
            max={200}
            value={chunkSize}
            onChange={(e) => setChunkSize(Number(e.target.value) || 80)}
            style={{ width: 84 }}
          />
          <button type="button" onClick={() => loadChunks(chunkSize)} disabled={busy}>
            <RefreshCw size={14} /> 청크 다시 나누기
          </button>
        </div>

        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {chunks.map((c, idx) => (
            <button
              key={c.chunk_index}
              type="button"
              className={`tab-btn ${idx === activeIdx ? 'active' : ''}`}
              onClick={() => {
                setActiveIdx(idx);
                setResponseText('');
                setValidation(null);
                setStatusMsg('');
              }}
            >
              청크 {c.chunk_index} ({c.expected_ids[0]}-{c.expected_ids[c.expected_ids.length - 1]})
            </button>
          ))}
        </div>
      </div>

      {statusMsg && (
        <div
          style={{
            padding: '10px 12px',
            borderRadius: 8,
            background: validation && !validation.ok ? 'rgba(239, 68, 68, 0.14)' : 'rgba(59, 130, 246, 0.14)',
            border: `1px solid ${validation && !validation.ok ? '#ef4444' : '#3b82f6'}`,
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          {validation && !validation.ok ? <AlertCircle size={16} color="#f87171" /> : <CheckCircle2 size={16} color="#60a5fa" />}
          <span>{statusMsg}</span>
        </div>
      )}

      {currentChunk && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong>1. 내보내기 프롬프트 ({currentChunk.expected_ids.length}줄)</strong>
              <button type="button" className="primary" onClick={copyPrompt}>
                <Copy size={14} /> 프롬프트 + 대사 복사
              </button>
            </div>
            <textarea
              readOnly
              value={currentChunk.prompt_text}
              rows={15}
              style={{ width: '100%', resize: 'vertical', lineHeight: 1.45 }}
            />
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong>2. 외부 AI 응답 붙여넣기</strong>
              <button type="button" className="primary" onClick={handleValidate} disabled={busy || !responseText.trim()}>
                <ShieldCheck size={14} /> 검증하기
              </button>
            </div>
            <textarea
              placeholder="웹 제미나이 등에서 받은 [번호] 대사 결과를 그대로 붙여넣어 주세요..."
              value={responseText}
              onChange={(e) => setResponseText(e.target.value)}
              rows={15}
              style={{ width: '100%', resize: 'vertical', lineHeight: 1.45 }}
            />
          </div>
        </div>
      )}

      {validation && (
        <div
          style={{
            border: '1px solid var(--border)',
            borderRadius: 10,
            padding: 14,
            background: 'var(--bg-elev)',
            display: 'flex',
            flexDirection: 'column',
            gap: 10,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <strong>
              검증 결과: {validation.ok ? '통과' : '불일치 감지'} · 정상 매칭 {Object.keys(validation.parsed_map).length}/
              {currentChunk?.expected_ids.length || 0}줄
            </strong>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {validation.retry_prompt && (
                <button type="button" onClick={copyRetryPrompt}>
                  <Copy size={14} /> 누락·오류 구간 재요청 복사
                </button>
              )}
              {!validation.ok && Object.keys(validation.parsed_map).length > 0 && (
                <button type="button" onClick={() => handleApply(true)} disabled={busy}>
                  정상 매칭 {Object.keys(validation.parsed_map).length}줄만 부분 적용
                </button>
              )}
              <button
                type="button"
                className="primary"
                onClick={() => handleApply(false)}
                disabled={busy || !validation.ok}
              >
                <ClipboardCheck size={14} /> 전체 타임스탬프 재조립 적용
              </button>
            </div>
          </div>

          {(!validation.ok || validation.suspicious_ids.length > 0) && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 260, overflowY: 'auto' }}>
              {validation.bad_lines.map((b, i) => (
                <div key={i} style={{ fontSize: 13, color: '#fca5a5' }}>
                  형식 오류 (응답 {b.line}번째 줄): {b.text}
                </div>
              ))}
              {validation.missing_ids.map((mid) => (
                <div
                  key={mid}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '70px 1fr 1fr',
                    gap: 10,
                    padding: '6px 8px',
                    borderRadius: 6,
                    background: 'rgba(239, 68, 68, 0.12)',
                    fontSize: 13,
                  }}
                >
                  <span style={{ color: '#fca5a5', fontWeight: 600 }}>[{mid}] 누락</span>
                  <span>{validation.original_slice[String(mid)]}</span>
                  <span style={{ color: '#9ca3af' }}>(응답에 없음 · 오른쪽 입력창에서 보완 후 재검증)</span>
                </div>
              ))}
              {validation.suspicious_ids.map((sid) => (
                <div
                  key={`s-${sid}`}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '70px 1fr 1fr',
                    gap: 10,
                    padding: '6px 8px',
                    borderRadius: 6,
                    background: 'rgba(245, 158, 11, 0.12)',
                    fontSize: 13,
                  }}
                >
                  <span style={{ color: '#fcd34d', fontWeight: 600 }}>[{sid}] 급변</span>
                  <span>{validation.original_slice[String(sid)]}</span>
                  <span>{validation.parsed_map[String(sid)]}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
