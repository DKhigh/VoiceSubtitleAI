import React, { useCallback, useEffect, useState } from 'react';
import { Cpu, FileDiff, FileText, FlaskConical, Layers, ListVideo, Settings, Sparkles, Wand2 } from 'lucide-react';
import { api, formatTimeShort } from './api';
import { AudioPlayerBar } from './components/AudioPlayerBar';
import { BatchQueueDrawer } from './components/BatchQueueDrawer';
import { DiffViewer } from './components/DiffViewer';
import { EvalPanel } from './components/EvalPanel';
import { ExternalAiWizard } from './components/ExternalAiWizard';
import { GlossaryLearnToast } from './components/GlossaryLearnToast';
import { SettingsPanel } from './components/SettingsPanel';
import { SidebarLibrary } from './components/SidebarLibrary';
import { SubtitleEditor } from './components/SubtitleEditor';
import { useAudioSync } from './hooks/useAudioSync';
import { useEventStream } from './hooks/useEventStream';
import {
  AppSettings,
  DaemonHealth,
  JobItem,
  LearnCandidate,
  ModelCatalogItem,
  RecordingDetail,
  RecordingSummary,
  SearchHit,
} from './types';

export function App() {
  const [recordings, setRecordings] = useState<RecordingSummary[]>([]);
  const [activeId, setActiveId] = useState<number | null>(null);
  const [activeRec, setActiveRec] = useState<RecordingDetail | null>(null);
  const [activeTab, setActiveTab] = useState<'edit' | 'diff' | 'summary' | 'external'>('edit');

  const [daemonHealth, setDaemonHealth] = useState<DaemonHealth>({ ready: false, status: 'loading' });
  const [modelCatalog, setModelCatalog] = useState<ModelCatalogItem[]>([]);
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [jobs, setJobs] = useState<JobItem[]>([]);

  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState<SearchHit[]>([]);
  const [isSearching, setIsSearching] = useState(false);

  const [queueOpen, setQueueOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [evalOpen, setEvalOpen] = useState(false);
  const [evalRefreshSignal, setEvalRefreshSignal] = useState(0);
  const [busy, setBusy] = useState(false);
  const [diffRefreshKey, setDiffRefreshKey] = useState(0);
  const [bannerMsg, setBannerMsg] = useState('');
  const [bannerKind, setBannerKind] = useState<'info' | 'error'>('info');

  const showBanner = useCallback((msg: string, kind: 'info' | 'error' = 'info') => {
    setBannerKind(kind);
    setBannerMsg(msg);
  }, []);

  useEffect(() => {
    if (!bannerMsg) return;
    const ms = bannerKind === 'error' ? 9000 : 5000;
    const t = setTimeout(() => setBannerMsg(''), ms);
    return () => clearTimeout(t);
  }, [bannerMsg, bannerKind]);

  const [learnCandidate, setLearnCandidate] = useState<LearnCandidate | null>(null);
  const [savedLearnInfo, setSavedLearnInfo] = useState<{ wrong: string; right: string; remainingCount: number } | null>(
    null,
  );

  const loadRecordings = useCallback(async () => {
    const res = await api.listRecordings();
    setRecordings(res.recordings);
    return res.recordings;
  }, []);

  const loadDetail = useCallback(async (id: number) => {
    const rec = await api.getRecording(id);
    setActiveRec(rec);
    setDiffRefreshKey((k) => k + 1);
    return rec;
  }, []);

  const refreshHealthAndJobs = useCallback(async () => {
    const [h, j] = await Promise.all([api.getHealth(), api.listJobs()]);
    setDaemonHealth(h.daemon);
    setModelCatalog(h.modelCatalog);
    setJobs(j.jobs);
  }, []);

  useEffect(() => {
    Promise.all([loadRecordings(), api.getSettings(), refreshHealthAndJobs()]).then(([recs, cfg]) => {
      setSettings(cfg);
      if (recs.length > 0) {
        setActiveId(recs[0].id);
        loadDetail(recs[0].id);
      }
    });
    const timer = setInterval(() => {
      api.getHealth().then((h) => setDaemonHealth(h.daemon)).catch(() => {});
    }, 5000);
    return () => clearInterval(timer);
  }, [loadRecordings, loadDetail, refreshHealthAndJobs]);

  useEffect(() => {
    const q = searchQuery.trim();
    if (!q) {
      setSearchResults([]);
      return;
    }
    setIsSearching(true);
    const t = setTimeout(() => {
      api
        .search(q)
        .then((res) => setSearchResults(res.results))
        .finally(() => setIsSearching(false));
    }, 180);
    return () => clearTimeout(t);
  }, [searchQuery]);

  const handleSseEvent = useCallback(
    (eventType: string, data: any) => {
      if (eventType === 'job_updated') {
        api.listJobs().then((r) => setJobs(r.jobs));
      } else if (eventType === 'recording_created') {
        loadRecordings();
        if (data?.recording?.id) {
          setActiveId(data.recording.id);
          loadDetail(data.recording.id);
        }
      } else if (eventType === 'daemon_status') {
        setDaemonHealth(data);
      } else if (eventType === 'eval_updated') {
        setEvalRefreshSignal((k) => k + 1);
      }
    },
    [loadRecordings, loadDetail],
  );
  useEventStream(handleSseEvent);

  const handleSelectRecording = useCallback(
    (id: number) => {
      setActiveId(id);
      loadDetail(id);
    },
    [loadDetail],
  );

  const audioSync = useAudioSync(activeId, activeRec?.segments || [], handleSelectRecording);

  const handleSaveSegment = async (segId: number, newText: string) => {
    try {
      const res = await api.updateSegment(segId, newText);
      if (activeRec) {
        setActiveRec({
          ...activeRec,
          segments: activeRec.segments.map((s) => (s.id === segId ? res.segment : s)),
        });
        setDiffRefreshKey((k) => k + 1);
      }
      if (res.learnCandidate) {
        setSavedLearnInfo(null);
        setLearnCandidate({ ...res.learnCandidate, segmentId: segId });
      }
    } catch (err: any) {
      showBanner(`자막 저장 실패: ${err?.message || '알 수 없는 오류'}`, 'error');
    }
  };

  const handleDeleteSegment = async (segId: number) => {
    try {
      await api.deleteSegment(segId);
      if (activeRec) {
        setActiveRec({
          ...activeRec,
          segments: activeRec.segments.filter((s) => s.id !== segId),
        });
      }
    } catch (err: any) {
      showBanner(`줄 삭제 실패: ${err?.message || '알 수 없는 오류'}`, 'error');
    }
  };

  const activeJobsCount = jobs.filter((j) => j.status === 'queued' || j.status === 'running').length;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="top-left">
          <span className="brand">VoiceSubtitleAI</span>
          <span className="pill" title={daemonHealth.gpuName || '공유 GPU STT 데몬 상태'}>
            <span
              className="dot"
              style={{
                background: daemonHealth.ready
                  ? '#22c55e'
                  : daemonHealth.status === 'loading'
                    ? '#f59e0b'
                    : '#ef4444',
              }}
            />
            <Cpu size={13} />
            <span>
              {daemonHealth.ready
                ? `vLLM 준비 (${daemonHealth.activeModel || 'cohere'})`
                : daemonHealth.loadingMessage || 'vLLM 서버 오프라인'}
            </span>
          </span>
        </div>

        <div className="top-right">
          {bannerMsg && (
            <span
              onClick={() => setBannerMsg('')}
              title="클릭해 닫기"
              style={{
                fontSize: 13,
                color: bannerKind === 'error' ? '#fca5a5' : '#93c5fd',
                cursor: 'pointer',
                maxWidth: 420,
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
            >
              {bannerMsg}
            </span>
          )}
          <button type="button" className={activeJobsCount > 0 ? 'primary' : ''} onClick={() => setQueueOpen(true)}>
            <ListVideo size={15} />
            변환 대기열 {activeJobsCount > 0 ? `(${activeJobsCount}건 진행 중)` : ''}
          </button>
          <button type="button" onClick={() => setEvalOpen(true)}>
            <FlaskConical size={15} /> 자동 평가 · 개선
          </button>
          <button type="button" onClick={() => setSettingsOpen(true)}>
            <Settings size={15} /> 설정 · 사전
          </button>
        </div>
      </header>

      <div className="main-layout">
        <SidebarLibrary
          recordings={recordings}
          activeId={activeId}
          onSelect={handleSelectRecording}
          onRename={async (id, newTitle) => {
            try {
              const updated = await api.renameRecording(id, newTitle);
              await loadRecordings();
              if (activeId === id) setActiveRec(updated);
              showBanner('제목을 변경했어요');
            } catch (err: any) {
              showBanner(`제목 변경 실패: ${err?.message || '알 수 없는 오류'}`, 'error');
            }
          }}
          onDelete={async (id) => {
            try {
              await api.deleteRecording(id);
              const recs = await loadRecordings();
              if (activeId === id) {
                const nextId = recs[0]?.id ?? null;
                setActiveId(nextId);
                if (nextId) loadDetail(nextId);
                else setActiveRec(null);
              }
              showBanner('자막을 삭제했어요');
            } catch (err: any) {
              showBanner(`삭제 실패: ${err?.message || '알 수 없는 오류'}`, 'error');
            }
          }}
          searchQuery={searchQuery}
          searchResults={searchResults}
          isSearching={isSearching}
          onSearchChange={setSearchQuery}
          onJumpHit={(recId, startSec) => audioSync.jumpTo(recId, startSec)}
        />

        <main className="workspace">
          {!activeRec ? (
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center', gap: 12, color: 'var(--text-muted)' }}>
              <div>왼쪽 목록에서 자막을 고르거나 새 녹음 파일을 변환해 보세요</div>
              <button type="button" className="primary" onClick={() => setQueueOpen(true)}>
                <ListVideo size={15} /> 변환 대기열 열기
              </button>
            </div>
          ) : (
            <>
              <AudioPlayerBar
                recording={activeRec}
                audioRef={audioSync.audioRef}
                currentTime={audioSync.currentTime}
                duration={audioSync.duration}
                isPlaying={audioSync.isPlaying}
                playbackRate={audioSync.playbackRate}
                onTimeUpdate={audioSync.setCurrentTime}
                onPlayStateChange={audioSync.setIsPlaying}
                onLoadedMetadata={audioSync.handleLoadedMetadata}
                onTogglePlay={audioSync.togglePlay}
                onSkip={audioSync.skipBy}
                onRateChange={audioSync.setPlaybackRate}
                onJumpSec={(sec) => audioSync.jumpTo(activeRec.id, sec)}
              />

              <div className="tabs-bar">
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <strong style={{ fontSize: 15 }}>{activeRec.title}</strong>
                  <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{activeRec.segments.length}줄</span>
                </div>

                <div className="tab-group">
                  <button
                    type="button"
                    className={`tab-btn ${activeTab === 'edit' ? 'active' : ''}`}
                    onClick={() => setActiveTab('edit')}
                  >
                    <FileText size={14} /> 자막 편집
                  </button>
                  <button
                    type="button"
                    className={`tab-btn ${activeTab === 'diff' ? 'active' : ''}`}
                    onClick={() => setActiveTab('diff')}
                  >
                    <FileDiff size={14} /> 원본 비교 (Diff)
                  </button>
                  <button
                    type="button"
                    className={`tab-btn ${activeTab === 'external' ? 'active' : ''}`}
                    onClick={() => setActiveTab('external')}
                  >
                    <Wand2 size={14} /> 외부 AI 안전 교정
                  </button>
                  <button
                    type="button"
                    className={`tab-btn ${activeTab === 'summary' ? 'active' : ''}`}
                    onClick={() => setActiveTab('summary')}
                  >
                    <Layers size={14} /> 요약 · 챕터
                  </button>
                </div>
              </div>

              <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
                {activeTab === 'edit' && (
                  <SubtitleEditor
                    recording={activeRec}
                    activeSegmentId={audioSync.activeSegmentId}
                    onJumpSec={(sec) => audioSync.jumpTo(activeRec.id, sec)}
                    onSaveSegment={handleSaveSegment}
                    onDeleteSegment={handleDeleteSegment}
                    onMergeSentences={async () => {
                      setBusy(true);
                      try {
                        const res = await api.mergeSentences(activeRec.id);
                        setActiveRec(res.recording);
                        setDiffRefreshKey((k) => k + 1);
                        showBanner(
                          res.mergedCount > 0
                            ? `문장 정리 완료: ${res.beforeCount}줄 → ${res.afterCount}줄 (${res.mergedCount}개 구간 병합)`
                            : '이미 문장 단위로 정리되어 있어요'
                        );
                      } catch (e: any) {
                        showBanner(`문장 정리 실패: ${e?.message || '알 수 없는 오류'}`, 'error');
                      } finally {
                        setBusy(false);
                      }
                    }}
                    onSimpleReplace={async () => {
                      setBusy(true);
                      try {
                        const res = await api.runSimpleReplace(activeRec.id);
                        setActiveRec(res.recording);
                        setDiffRefreshKey((k) => k + 1);
                        showBanner(`단순 치환으로 ${res.changedCount}줄을 고쳤어요`);
                      } catch (e: any) {
                        showBanner(`단순 치환 실패: ${e?.message || '알 수 없는 오류'}`, 'error');
                      } finally {
                        setBusy(false);
                      }
                    }}
                    onOllamaPostprocess={async () => {
                      setBusy(true);
                      showBanner('로컬 Ollama로 자막을 교정하고 있어요...');
                      try {
                        const res = await api.runOllamaPostprocess(activeRec.id);
                        setActiveRec(res.recording);
                        setDiffRefreshKey((k) => k + 1);
                        showBanner(res.message);
                      } catch (e: any) {
                        showBanner(e?.message || 'Ollama 후처리 실패', 'error');
                      } finally {
                        setBusy(false);
                      }
                    }}
                    onSaveToOutput={async () => {
                      try {
                        const res = await api.saveToOutput(activeRec.id);
                        showBanner(`output 폴더에 저장했어요 (${res.stem}.srt / .txt)`);
                      } catch (e: any) {
                        showBanner(`output 저장 실패: ${e?.message || '알 수 없는 오류'}`, 'error');
                      }
                    }}
                    onRegisterGolden={async () => {
                      try {
                        const res = await api.registerGoldenSet(activeRec.id);
                        showBanner(`'${res.name}' (${res.count}줄)을 자동 평가 골든셋으로 등록했어요`);
                      } catch (e: any) {
                        showBanner(`골든셋 등록 실패: ${e?.message || '알 수 없는 오류'}`, 'error');
                      }
                    }}
                    isBusy={busy}
                  />
                )}

                {activeTab === 'diff' && (
                  <DiffViewer
                    recordingId={activeRec.id}
                    refreshKey={diffRefreshKey}
                    onJumpSec={(sec) => audioSync.jumpTo(activeRec.id, sec)}
                  />
                )}

                {activeTab === 'external' && (
                  <ExternalAiWizard
                    recordingId={activeRec.id}
                    onApplied={() => loadDetail(activeRec.id)}
                  />
                )}

                {activeTab === 'summary' && (
                  <div className="scroll-area" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <strong>녹음 요약 및 챕터 목차</strong>
                      <button
                        type="button"
                        className="primary"
                        disabled={busy}
                        onClick={async () => {
                          setBusy(true);
                          setBannerMsg('요약과 챕터를 만들고 있어요...');
                          try {
                            const updated = await api.generateChaptersSummary(activeRec.id);
                            setActiveRec(updated);
                            setBannerMsg('요약과 챕터를 생성했어요');
                          } catch (e: any) {
                            setBannerMsg(e.message || '요약 생성 실패');
                          } finally {
                            setBusy(false);
                          }
                        }}
                      >
                        <Sparkles size={14} /> 로컬 AI 요약·챕터 만들기
                      </button>
                    </div>

                    <div style={{ padding: 14, borderRadius: 10, border: '1px solid var(--border)', background: '#0d1422', whiteSpace: 'pre-wrap', lineHeight: 1.6 }}>
                      {activeRec.summary_md || '아직 생성된 요약이 없어요'}
                    </div>

                    <div>
                      <strong style={{ display: 'block', marginBottom: 8 }}>챕터 목차</strong>
                      {(!activeRec.chapters || activeRec.chapters.length === 0) ? (
                        <div style={{ color: 'var(--text-muted)' }}>생성된 챕터가 없어요</div>
                      ) : (
                        activeRec.chapters.map((ch, idx) => (
                          <div
                            key={idx}
                            onClick={() => audioSync.jumpTo(activeRec.id, ch.start_sec)}
                            className="rec-card"
                            style={{ display: 'flex', alignItems: 'center', gap: 10, borderColor: 'var(--border)' }}
                          >
                            <span className="ts-btn">{formatTimeShort(ch.start_sec)}</span>
                            <span>{ch.title}</span>
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </main>
      </div>

      <GlossaryLearnToast
        candidate={learnCandidate}
        savedInfo={savedLearnInfo}
        onRegister={async (wrong, right, kind) => {
          try {
            const res = await api.learnGlossary(wrong, right, kind, activeRec?.id);
            setLearnCandidate(null);
            if (res.added) {
              setSavedLearnInfo({ wrong, right, remainingCount: res.remainingCount });
            } else {
              showBanner(res.message);
            }
          } catch (e: any) {
            showBanner(`사전 등록 실패: ${e?.message || '알 수 없는 오류'}`, 'error');
          }
        }}
        onApplyBulk={async (wrong, right) => {
          if (!activeRec) return;
          try {
            const res = await api.applyWordBulk(activeRec.id, wrong, right);
            setActiveRec(res.recording);
            setDiffRefreshKey((k) => k + 1);
            setSavedLearnInfo(null);
            showBanner(`나머지 ${res.changedCount}줄에도 일괄 적용했어요`);
          } catch (e: any) {
            showBanner(`일괄 적용 실패: ${e?.message || '알 수 없는 오류'}`, 'error');
          }
        }}
        onClose={() => {
          setLearnCandidate(null);
          setSavedLearnInfo(null);
        }}
      />

      <BatchQueueDrawer
        isOpen={queueOpen}
        jobs={jobs}
        settings={settings}
        onClose={() => setQueueOpen(false)}
        onJobsChanged={() => api.listJobs().then((r) => setJobs(r.jobs))}
        onSettingsChanged={setSettings}
      />

      <SettingsPanel
        isOpen={settingsOpen}
        settings={settings}
        modelCatalog={modelCatalog}
        onClose={() => setSettingsOpen(false)}
        onSettingsSaved={setSettings}
      />

      <EvalPanel isOpen={evalOpen} evalRefreshSignal={evalRefreshSignal} onClose={() => setEvalOpen(false)} />
    </div>
  );
}

export default App;
