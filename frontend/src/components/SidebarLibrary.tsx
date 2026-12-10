import React, { useState } from 'react';
import { FileAudio, Pencil, Search, Trash2, X } from 'lucide-react';
import { formatTimeShort } from '../api';
import { RecordingSummary, SearchHit } from '../types';

interface Props {
  recordings: RecordingSummary[];
  activeId: number | null;
  onSelect: (id: number) => void;
  onRename: (id: number, newTitle: string) => void;
  onDelete: (id: number) => void;
  searchQuery: string;
  searchResults: SearchHit[];
  isSearching: boolean;
  onSearchChange: (q: string) => void;
  onJumpHit: (recordingId: number, startSec: number) => void;
}

export const SidebarLibrary: React.FC<Props> = ({
  recordings,
  activeId,
  onSelect,
  onRename,
  onDelete,
  searchQuery,
  searchResults,
  isSearching,
  onSearchChange,
  onJumpHit,
}) => {
  const [editingId, setEditingId] = useState<number | null>(null);
  const [draftTitle, setDraftTitle] = useState('');

  const startRename = (rec: RecordingSummary, e: React.MouseEvent) => {
    e.stopPropagation();
    setEditingId(rec.id);
    setDraftTitle(rec.title);
  };

  const commitRename = (id: number) => {
    if (draftTitle.trim()) {
      onRename(id, draftTitle.trim());
    }
    setEditingId(null);
  };

  return (
    <aside className="sidebar">
      <div style={{ padding: '12px', borderBottom: '1px solid var(--border)' }}>
        <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
          <Search size={15} style={{ position: 'absolute', left: 10, color: 'var(--text-muted)' }} />
          <input
            type="text"
            placeholder="전체 자막 키워드 검색..."
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            style={{ width: '100%', paddingLeft: 32, paddingRight: searchQuery ? 30 : 10 }}
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => onSearchChange('')}
              style={{
                position: 'absolute',
                right: 4,
                padding: 4,
                border: 'none',
                background: 'transparent',
              }}
              title="검색어 지우기"
            >
              <X size={14} />
            </button>
          )}
        </div>
      </div>

      <div className="scroll-area" style={{ padding: '10px' }}>
        {searchQuery.trim() ? (
          <div>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 8 }}>
              {isSearching ? '검색 중이에요...' : `검색 결과 ${searchResults.length}건`}
            </div>
            {!isSearching && searchResults.length === 0 && (
              <div style={{ padding: '20px 8px', textAlign: 'center', color: 'var(--text-muted)' }}>
                일치하는 대사가 없어요
              </div>
            )}
            {searchResults.map((hit) => (
              <div
                key={hit.id}
                className="rec-card"
                onClick={() => onJumpHit(hit.recording_id, hit.start_sec)}
                style={{ borderColor: 'var(--border)', background: 'var(--bg-elev)' }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: '#93c5fd', marginBottom: 4 }}>
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 190 }}>
                    {hit.recording_title}
                  </span>
                  <span>{formatTimeShort(hit.start_sec)}</span>
                </div>
                <div
                  style={{ fontSize: 13, lineHeight: 1.45 }}
                  dangerouslySetInnerHTML={{ __html: hit.snippet_html }}
                />
              </div>
            ))}
          </div>
        ) : (
          <div>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 8 }}>
              자막 보관함 ({recordings.length}개)
            </div>
            {recordings.length === 0 && (
              <div style={{ padding: '28px 10px', textAlign: 'center', color: 'var(--text-muted)' }}>
                아직 변환된 자막이 없어요. 상단 변환 대기열에서 파일을 추가해 보세요
              </div>
            )}
            {recordings.map((rec) => (
              <div
                key={rec.id}
                className={`rec-card ${rec.id === activeId ? 'active' : ''}`}
                onClick={() => onSelect(rec.id)}
              >
                {editingId === rec.id ? (
                  <input
                    type="text"
                    value={draftTitle}
                    autoFocus
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => setDraftTitle(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') commitRename(rec.id);
                      if (e.key === 'Escape') setEditingId(null);
                    }}
                    onBlur={() => commitRename(rec.id)}
                    style={{ width: '100%' }}
                  />
                ) : (
                  <>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                      <div style={{ fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {rec.title}
                      </div>
                      <div style={{ display: 'flex', gap: 2, flexShrink: 0 }}>
                        <button
                          type="button"
                          onClick={(e) => startRename(rec, e)}
                          style={{ padding: 4, border: 'none', background: 'transparent' }}
                          title="제목 변경"
                        >
                          <Pencil size={13} />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onDelete(rec.id);
                          }}
                          style={{ padding: 4, border: 'none', background: 'transparent', color: '#f87171' }}
                          title="삭제"
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 5, fontSize: 12, color: 'var(--text-muted)' }}>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                        <FileAudio size={12} />
                        {formatTimeShort(rec.duration_sec)}
                      </span>
                      {rec.track_count > 1 && <span>화자 {rec.track_count}트랙</span>}
                      {rec.audio_status === 'missing' ? (
                        <span style={{ color: '#9ca3af' }}>텍스트 전용</span>
                      ) : (
                        <span style={{ color: '#4ade80' }}>재생 가능</span>
                      )}
                    </div>
                  </>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
};
