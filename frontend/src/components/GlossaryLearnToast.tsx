import React from 'react';
import { BookPlus, CheckCheck, X } from 'lucide-react';
import { LearnCandidate } from '../types';

interface Props {
  candidate: LearnCandidate | null;
  savedInfo: { wrong: string; right: string; remainingCount: number } | null;
  onRegister: (wrong: string, right: string, kind: 'exact' | 'context') => void;
  onApplyBulk: (wrong: string, right: string) => void;
  onClose: () => void;
}

export const GlossaryLearnToast: React.FC<Props> = ({
  candidate,
  savedInfo,
  onRegister,
  onApplyBulk,
  onClose,
}) => {
  if (!candidate && !savedInfo) return null;

  return (
    <div className="toast-bar">
      <BookPlus size={18} color="#60a5fa" style={{ flexShrink: 0 }} />
      {savedInfo ? (
        <div style={{ flex: 1 }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>
            사전에 등록되었어요 ({savedInfo.wrong} → {savedInfo.right})
          </div>
          {savedInfo.remainingCount > 0 && (
            <button
              type="button"
              className="primary"
              onClick={() => onApplyBulk(savedInfo.wrong, savedInfo.right)}
              style={{ marginTop: 4 }}
            >
              <CheckCheck size={14} /> 이 녹음의 나머지 {savedInfo.remainingCount}곳도 일괄 적용하기
            </button>
          )}
        </div>
      ) : candidate ? (
        <div style={{ flex: 1 }}>
          <div style={{ fontWeight: 600, marginBottom: 6 }}>
            '{candidate.wrong}' → '{candidate.right}' 규칙을 glossary.txt에 등록할까요?
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="primary"
              onClick={() => onRegister(candidate.wrong, candidate.right, 'exact')}
            >
              확정 치환 (-&gt;)
            </button>
            <button
              type="button"
              onClick={() => onRegister(candidate.wrong, candidate.right, 'context')}
            >
              문맥 후보 (?&gt;)
            </button>
          </div>
        </div>
      ) : null}

      <button type="button" onClick={onClose} style={{ padding: 4, border: 'none', background: 'transparent' }}>
        <X size={16} />
      </button>
    </div>
  );
};
