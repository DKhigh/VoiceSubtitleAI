import React, { useEffect, useState } from 'react';
import { formatTimeShort, api } from '../api';
import { DiffResponse } from '../types';

interface Props {
  recordingId: number;
  refreshKey: number;
  onJumpSec: (sec: number) => void;
}

export const DiffViewer: React.FC<Props> = ({ recordingId, refreshKey, onJumpSec }) => {
  const [onlyChanged, setOnlyChanged] = useState(true);
  const [diff, setDiff] = useState<DiffResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .getDiff(recordingId, onlyChanged)
      .then((res) => {
        if (!cancelled) setDiff(res);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [recordingId, onlyChanged, refreshKey]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0 }}>
      <div
        style={{
          padding: '10px 18px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <div>
          {diff ? (
            <span>
              전체 {diff.totalSegments}줄 중 <strong>{diff.changedSegments}줄</strong>이 교정되었어요
            </span>
          ) : (
            <span>비교 불러오는 중...</span>
          )}
        </div>
        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
          <input type="checkbox" checked={onlyChanged} onChange={(e) => setOnlyChanged(e.target.checked)} />
          변경된 줄만 보기
        </label>
      </div>

      <div className="scroll-area">
        {loading && <div style={{ color: 'var(--text-muted)' }}>비교 내역을 불러오고 있어요...</div>}
        {!loading && diff && diff.items.length === 0 && (
          <div style={{ padding: '40px 12px', textAlign: 'center', color: 'var(--text-muted)' }}>
            원본(_raw)과 달라진 줄이 없어요
          </div>
        )}
        {diff?.items.map((item) => (
          <div
            key={item.id}
            style={{
              display: 'grid',
              gridTemplateColumns: '76px 1fr 1fr',
              gap: 12,
              padding: '10px 12px',
              borderRadius: 8,
              border: '1px solid var(--border)',
              background: item.changed ? 'rgba(59, 130, 246, 0.06)' : 'transparent',
              marginBottom: 8,
            }}
          >
            <div>
              <button type="button" className="ts-btn" onClick={() => onJumpSec(item.start_sec)}>
                {formatTimeShort(item.start_sec)}
              </button>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>#{item.seq_index}</div>
            </div>
            <div style={{ color: '#cbd5e1', lineHeight: 1.5 }}>{item.raw_text}</div>
            <div style={{ lineHeight: 1.5 }}>
              {item.tokens.map((tok, i) => {
                if (tok.op === 'delete') {
                  return (
                    <span
                      key={i}
                      style={{
                        background: 'rgba(239, 68, 68, 0.22)',
                        color: '#fca5a5',
                        padding: '1px 4px',
                        borderRadius: 4,
                        marginRight: 4,
                      }}
                    >
                      {tok.text}
                    </span>
                  );
                }
                if (tok.op === 'insert') {
                  return (
                    <span
                      key={i}
                      style={{
                        background: 'rgba(34, 197, 94, 0.22)',
                        color: '#86efac',
                        padding: '1px 4px',
                        borderRadius: 4,
                        marginRight: 4,
                        fontWeight: 600,
                      }}
                    >
                      {tok.text}
                    </span>
                  );
                }
                return (
                  <span key={i} style={{ marginRight: 4 }}>
                    {tok.text}
                  </span>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
