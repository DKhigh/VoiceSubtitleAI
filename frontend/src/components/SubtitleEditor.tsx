import React, { useEffect, useRef, useState } from 'react';
import { AlertTriangle, AlignLeft, Award, Check, Download, FolderOutput, Sparkles, Trash2, Wand2, X } from 'lucide-react';
import { formatTimeShort } from '../api';
import { RecordingDetail, SegmentItem } from '../types';

interface Props {
  recording: RecordingDetail;
  activeSegmentId: number | null;
  onJumpSec: (sec: number) => void;
  onSaveSegment: (segmentId: number, newText: string) => void;
  onDeleteSegment: (segmentId: number) => void;
  onMergeSentences: () => void;
  onSimpleReplace: () => void;
  onOllamaPostprocess: () => void;
  onSaveToOutput: () => void;
  onRegisterGolden: () => void;
  isBusy: boolean;
}

export const SubtitleEditor: React.FC<Props> = ({
  recording,
  activeSegmentId,
  onJumpSec,
  onSaveSegment,
  onDeleteSegment,
  onMergeSentences,
  onSimpleReplace,
  onOllamaPostprocess,
  onSaveToOutput,
  onRegisterGolden,
  isBusy,
}) => {
  const [editingId, setEditingId] = useState<number | null>(null);
  const [draftText, setDraftText] = useState('');
  const rowRefs = useRef<Record<number, HTMLDivElement | null>>({});

  useEffect(() => {
    if (activeSegmentId && rowRefs.current[activeSegmentId]) {
      rowRefs.current[activeSegmentId]?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  }, [activeSegmentId]);

  const startEdit = (seg: SegmentItem) => {
    setEditingId(seg.id);
    setDraftText(seg.edited_text);
  };

  const commitEdit = (seg: SegmentItem) => {
    if (draftText.trim() && draftText.trim() !== seg.edited_text) {
      onSaveSegment(seg.id, draftText.trim());
    }
    setEditingId(null);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0 }}>
      <div
        style={{
          padding: '10px 18px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ fontSize: 12, color: 'var(--text-muted)', paddingRight: 4 }}>
            총 {recording.segments.length}줄
          </span>
          <button type="button" onClick={onMergeSentences} disabled={isBusy} title="중간에 끊긴 줄을 문장 단위로 합칩니다 (타임라인 유지)">
            <AlignLeft size={14} /> 문장 정리
          </button>
          <button type="button" onClick={onSimpleReplace} disabled={isBusy} title="glossary.txt 확정 치환(->)을 즉시 적용합니다">
            <Wand2 size={14} /> 단순 치환 실행 (0.1초)
          </button>
          <button type="button" onClick={onOllamaPostprocess} disabled={isBusy} title="로컬 Ollama LLM 후처리를 수동 실행합니다">
            <Sparkles size={14} /> 로컬 AI 후처리
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <a
            href={`/api/recordings/${recording.id}/export?format=srt`}
            download={`${recording.title}.srt`}
            style={{ textDecoration: 'none' }}
          >
            <button type="button">
              <Download size={14} /> .srt
            </button>
          </a>
          <a
            href={`/api/recordings/${recording.id}/export?format=txt`}
            download={`${recording.title}.txt`}
            style={{ textDecoration: 'none' }}
          >
            <button type="button">
              <Download size={14} /> .txt
            </button>
          </a>
          <button type="button" onClick={onRegisterGolden} disabled={isBusy} title="현재 녹음을 정답 기준셋에 추가해 자동 평가에 활용합니다">
            <Award size={14} /> 골든셋 등록
          </button>
          <button type="button" className="primary" onClick={onSaveToOutput} disabled={isBusy}>
            <FolderOutput size={14} /> output 저장
          </button>
        </div>
      </div>

      <div className="scroll-area">
        {recording.segments.length === 0 ? (
          <div style={{ padding: '40px 12px', textAlign: 'center', color: 'var(--text-muted)' }}>
            표시할 자막이 없어요
          </div>
        ) : (
          recording.segments.map((seg) => {
            const isActive = seg.id === activeSegmentId;
            const isEditing = seg.id === editingId;
            return (
              <div
                key={seg.id}
                ref={(el) => {
                  rowRefs.current[seg.id] = el;
                }}
                className={`seg-row ${isActive ? 'active' : ''} ${seg.is_hallucination ? 'hallu' : ''}`}
              >
                <button
                  type="button"
                  className="ts-btn"
                  onClick={() => onJumpSec(seg.start_sec)}
                  title="이 시점부터 재생"
                >
                  {formatTimeShort(seg.start_sec)}
                </button>

                <div>
                  {seg.speaker_label ? <span className="speaker-badge">{seg.speaker_label}</span> : null}
                </div>

                {isEditing ? (
                  <div style={{ display: 'flex', gap: 6, alignItems: 'flex-start' }}>
                    <textarea
                      rows={Math.min(5, Math.max(2, Math.ceil(draftText.length / 48)))}
                      value={draftText}
                      autoFocus
                      onChange={(e) => setDraftText(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                          e.preventDefault();
                          commitEdit(seg);
                        }
                        if (e.key === 'Escape') setEditingId(null);
                      }}
                      style={{ flex: 1, resize: 'vertical', lineHeight: 1.5 }}
                    />
                    <button type="button" className="primary" onClick={() => commitEdit(seg)} style={{ padding: '6px 8px' }}>
                      <Check size={14} />
                    </button>
                    <button type="button" onClick={() => setEditingId(null)} style={{ padding: '6px 8px' }}>
                      <X size={14} />
                    </button>
                  </div>
                ) : (
                  <div
                    onClick={() => startEdit(seg)}
                    style={{ cursor: 'text', lineHeight: 1.55, paddingTop: 2 }}
                    title="클릭해 바로 수정하기"
                  >
                    {seg.is_hallucination === 1 && (
                      <span
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 4,
                          color: 'var(--warn)',
                          fontSize: 12,
                          marginRight: 6,
                        }}
                      >
                        <AlertTriangle size={13} /> 반복 환각 의심
                      </span>
                    )}
                    <span>{seg.edited_text}</span>
                  </div>
                )}

                <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                  {seg.edit_source !== 'stt' && (
                    <span style={{ fontSize: 11, color: '#93c5fd', padding: '2px 6px', borderRadius: 6, background: '#172554' }}>
                      {seg.edit_source}
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={() => onDeleteSegment(seg.id)}
                    style={{ padding: 4, border: 'none', background: 'transparent', color: '#9ca3af' }}
                    title="이 줄 삭제"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
