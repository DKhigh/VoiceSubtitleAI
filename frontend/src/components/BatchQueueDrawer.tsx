import React, { useEffect, useState } from 'react';
import { FolderPlus, PlayCircle, RotateCw, Trash2, Upload, X, XCircle } from 'lucide-react';
import { api } from '../api';
import { AppSettings, JobItem } from '../types';

interface Props {
  isOpen: boolean;
  jobs: JobItem[];
  settings: AppSettings | null;
  onClose: () => void;
  onJobsChanged: () => void;
  onSettingsChanged: (s: AppSettings) => void;
}

export const BatchQueueDrawer: React.FC<Props> = ({
  isOpen,
  jobs,
  settings,
  onClose,
  onJobsChanged,
  onSettingsChanged,
}) => {
  const [pathInput, setPathInput] = useState('');
  const [outputName, setOutputName] = useState('');
  const [watchFolderInput, setWatchFolderInput] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [busy, setBusy] = useState(false);

  const SUPPORTED_EXTS = new Set([
    '.mp3', '.wav', '.m4a', '.flac', '.ogg', '.opus', '.aac', '.wma',
    '.mp4', '.mkv', '.webm', '.mov', '.avi', '.ts',
  ]);

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleFilesUpload = async (files: FileList | File[]) => {
    if (!files || files.length === 0) return;
    const arr = Array.from(files);
    const valid = arr.filter((f) => {
      const dot = f.name.lastIndexOf('.');
      const ext = dot >= 0 ? f.name.slice(dot).toLowerCase() : '';
      return SUPPORTED_EXTS.has(ext) || f.type.startsWith('audio/') || f.type.startsWith('video/');
    });
    const skippedCount = arr.length - valid.length;
    if (valid.length === 0) {
      setErrorMsg('지원하는 오디오·영상 파일(.mp3, .wav, .m4a, .mp4, .mkv 등)만 추가할 수 있어요.');
      return;
    }
    setBusy(true);
    setErrorMsg(skippedCount > 0 ? `지원하지 않는 파일 ${skippedCount}개는 제외하고 등록합니다.` : '');
    try {
      await api.enqueueFiles(valid, outputName);
      setOutputName('');
      onJobsChanged();
    } catch (e: any) {
      setErrorMsg(e.message || '파일 업로드 실패');
    } finally {
      setBusy(false);
    }
  };

  const handlePathsSubmit = async () => {
    const rawLines = pathInput
      .split(/\r?\n/)
      .map((s) => s.trim().replace(/^"|"$/g, ''))
      .filter(Boolean);
    if (rawLines.length === 0) return;
    setBusy(true);
    setErrorMsg('');
    try {
      await api.enqueuePaths(rawLines, outputName);
      setPathInput('');
      setOutputName('');
      onJobsChanged();
    } catch (e: any) {
      setErrorMsg(e.message || '경로 등록 실패');
    } finally {
      setBusy(false);
    }
  };

  const addWatchFolder = async () => {
    if (!settings || !watchFolderInput.trim()) return;
    const clean = watchFolderInput.trim().replace(/^"|"$/g, '');
    if (settings.watchFolders.includes(clean)) return;
    try {
      const updated = await api.saveSettings({ watchFolders: [...settings.watchFolders, clean] });
      onSettingsChanged(updated);
      setWatchFolderInput('');
    } catch (e: any) {
      setErrorMsg(e?.message || '감시 폴더 추가 실패');
    }
  };

  const removeWatchFolder = async (folder: string) => {
    if (!settings) return;
    try {
      const updated = await api.saveSettings({
        watchFolders: settings.watchFolders.filter((f) => f !== folder),
      });
      onSettingsChanged(updated);
    } catch (e: any) {
      setErrorMsg(e?.message || '감시 폴더 제거 실패');
    }
  };

  const toggleWatchEnabled = async (enabled: boolean) => {
    if (!settings) return;
    try {
      const updated = await api.saveSettings({ watchEnabled: enabled });
      onSettingsChanged(updated);
    } catch (e: any) {
      setErrorMsg(e?.message || '자동 감시 설정 변경 실패');
    }
  };

  const finishedJobs = jobs.filter((j) => j.status !== 'queued' && j.status !== 'running');
  const clearFinishedJobs = async () => {
    if (finishedJobs.length === 0) return;
    setBusy(true);
    try {
      await Promise.all(finishedJobs.map((j) => api.deleteJob(j.id)));
      onJobsChanged();
    } catch (e: any) {
      setErrorMsg(e?.message || '작업 기록 정리 실패');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div
          style={{
            padding: '14px 18px',
            borderBottom: '1px solid var(--border)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
          }}
        >
          <strong style={{ fontSize: 16 }}>다중 파일 변환 대기열 & OBS 감시 폴더</strong>
          <button type="button" onClick={onClose} style={{ padding: 6 }}>
            <X size={16} />
          </button>
        </div>

        <div className="scroll-area" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {errorMsg && (
            <div style={{ padding: 10, borderRadius: 8, background: 'rgba(239, 68, 68, 0.14)', border: '1px solid #ef4444' }}>
              {errorMsg}
            </div>
          )}

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              if (e.dataTransfer.files?.length) handleFilesUpload(e.dataTransfer.files);
            }}
            style={{
              border: `2px dashed ${isDragging ? '#3b82f6' : 'var(--border)'}`,
              borderRadius: 12,
              padding: 20,
              textAlign: 'center',
              background: isDragging ? 'rgba(59, 130, 246, 0.1)' : '#0d1422',
            }}
          >
            <Upload size={24} style={{ marginBottom: 6, color: '#60a5fa' }} />
            <div style={{ marginBottom: 10 }}>여기에 녹음·영상 파일 여러 개를 끌어다 놓거나 직접 선택해 보세요</div>
            <div style={{ display: 'flex', gap: 8, justifyContent: 'center', flexWrap: 'wrap' }}>
              <input
                type="text"
                placeholder="출력 제목 직접 지정 (단일 파일 전용, 선택)"
                value={outputName}
                onChange={(e) => setOutputName(e.target.value)}
                style={{ width: 280 }}
              />
              <label
                style={{
                  background: 'var(--accent)',
                  color: '#fff',
                  borderRadius: 8,
                  padding: '7px 14px',
                  cursor: 'pointer',
                  fontWeight: 600,
                }}
              >
                파일 선택하기
                <input
                  type="file"
                  multiple
                  accept=".mp3,.wav,.m4a,.flac,.ogg,.opus,.aac,.wma,.mp4,.mkv,.webm,.mov,.avi,.ts,audio/*,video/*"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    if (e.target.files) handleFilesUpload(e.target.files);
                    e.target.value = '';
                  }}
                />
              </label>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <strong>로컬 파일 경로 직접 추가 (복사 없는 빠른 처리)</strong>
            <div style={{ display: 'flex', gap: 8 }}>
              <textarea
                rows={2}
                placeholder="줄바꿈으로 구분해 여러 로컬 파일 경로를 입력할 수 있어요..."
                value={pathInput}
                onChange={(e) => setPathInput(e.target.value)}
                style={{ flex: 1 }}
              />
              <button type="button" className="primary" onClick={handlePathsSubmit} disabled={busy || !pathInput.trim()}>
                <PlayCircle size={15} /> 대기열 추가
              </button>
            </div>
          </div>

          {settings && (
            <div style={{ border: '1px solid var(--border)', borderRadius: 10, padding: 12, background: '#0d1422' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                <strong>OBS 녹음 감시 폴더 (Watch Folder)</strong>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={settings.watchEnabled}
                    onChange={(e) => toggleWatchEnabled(e.target.checked)}
                  />
                  자동 감시 켜기
                </label>
              </div>
              <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
                <input
                  type="text"
                  placeholder="예: D:\OBS_Recordings"
                  value={watchFolderInput}
                  onChange={(e) => setWatchFolderInput(e.target.value)}
                  style={{ flex: 1 }}
                />
                <button type="button" onClick={addWatchFolder}>
                  <FolderPlus size={14} /> 폴더 추가
                </button>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {settings.watchFolders.length === 0 ? (
                  <span style={{ color: 'var(--text-muted)', fontSize: 13 }}>등록된 감시 폴더가 없어요</span>
                ) : (
                  settings.watchFolders.map((f) => (
                    <span key={f} className="pill">
                      {f}
                      <button
                        type="button"
                        onClick={() => removeWatchFolder(f)}
                        style={{ padding: 2, border: 'none', background: 'transparent' }}
                      >
                        <Trash2 size={12} />
                      </button>
                    </span>
                  ))
                )}
              </div>
            </div>
          )}

          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <strong>작업 대기열 ({jobs.length}건)</strong>
              {finishedJobs.length > 0 && (
                <button type="button" onClick={clearFinishedJobs} disabled={busy} style={{ padding: '4px 10px', fontSize: 12 }}>
                  완료·실패 기록 정리 ({finishedJobs.length})
                </button>
              )}
            </div>
            {jobs.length === 0 ? (
              <div style={{ padding: 20, textAlign: 'center', color: 'var(--text-muted)' }}>대기 중인 작업이 없어요</div>
            ) : (
              jobs.map((j) => {
                const pct = j.total_chunks > 0 ? Math.round((j.completed_chunks / j.total_chunks) * 100) : 0;
                return (
                  <div
                    key={j.id}
                    style={{
                      border: '1px solid var(--border)',
                      borderRadius: 8,
                      padding: 10,
                      marginBottom: 8,
                      background: 'var(--bg-elev)',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                      <span style={{ fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        #{j.id} · {j.source_path.split(/[\\/]/).pop()}
                      </span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <span style={{ fontSize: 12, color: '#93c5fd' }}>
                          {j.stage_message} {j.total_chunks > 0 && !j.stage_message.includes('%') ? `(${pct}%)` : ''}
                        </span>
                        {(j.status === 'queued' || j.status === 'running') && (
                          <button type="button" onClick={() => api.cancelJob(j.id).then(onJobsChanged)} style={{ padding: '4px 8px' }}>
                            <XCircle size={13} /> 취소
                          </button>
                        )}
                        {(j.status === 'failed' || j.status === 'cancelled') && (
                          <button type="button" onClick={() => api.retryJob(j.id).then(onJobsChanged)} style={{ padding: '4px 8px' }}>
                            <RotateCw size={13} /> 재시도
                          </button>
                        )}
                        {(j.status !== 'queued' && j.status !== 'running') && (
                          <button
                            type="button"
                            title="대기열에서 제거"
                            onClick={() => api.deleteJob(j.id).then(onJobsChanged)}
                            style={{ padding: '4px 8px', color: '#94a3b8' }}
                          >
                            ✕
                          </button>
                        )}
                      </div>
                    </div>
                    {j.total_chunks > 0 && j.status === 'running' && (
                      <div style={{ height: 5, background: '#0f172a', borderRadius: 4, marginTop: 8, overflow: 'hidden' }}>
                        <div style={{ width: `${pct}%`, height: '100%', background: 'var(--accent)', transition: 'width 0.2s' }} />
                      </div>
                    )}
                    {j.error_message && <div style={{ fontSize: 12, color: '#fca5a5', marginTop: 6 }}>{j.error_message}</div>}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
