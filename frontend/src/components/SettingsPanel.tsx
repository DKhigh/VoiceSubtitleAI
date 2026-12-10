import React, { useEffect, useState } from 'react';
import { RefreshCw, Save, X } from 'lucide-react';
import { api } from '../api';
import { AppSettings, ModelCatalogItem } from '../types';

interface Props {
  isOpen: boolean;
  settings: AppSettings | null;
  modelCatalog: ModelCatalogItem[];
  onClose: () => void;
  onSettingsSaved: (s: AppSettings) => void;
}

export const SettingsPanel: React.FC<Props> = ({
  isOpen,
  settings,
  modelCatalog,
  onClose,
  onSettingsSaved,
}) => {
  const [tab, setTab] = useState<'general' | 'glossary' | 'prompts'>('general');
  const [draft, setDraft] = useState<AppSettings | null>(settings);
  const [glossaryText, setGlossaryText] = useState('');
  const [promptText, setPromptText] = useState('');
  const [titlePromptText, setTitlePromptText] = useState('');
  const [ollamaModels, setOllamaModels] = useState<string[]>([]);
  const [ollamaStatus, setOllamaStatus] = useState('');
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  useEffect(() => {
    if (!isOpen) return;
    api.getGlossary().then((r) => setGlossaryText(r.content));
    api.getPrompts().then((r) => {
      setPromptText(r.promptText);
      setTitlePromptText(r.titlePromptText);
    });
    api.getOllamaModels().then((r) => {
      setOllamaModels(r.models);
      setOllamaStatus(r.message);
    });
  }, [isOpen]);

  if (!isOpen || !draft) return null;

  const saveGeneral = async () => {
    setBusy(true);
    setMsg('');
    try {
      if (settings && draft.selectedModel !== settings.selectedModel) {
        await api.switchModel(draft.selectedModel);
      }
      const saved = await api.saveSettings(draft);
      onSettingsSaved(saved);
      setMsg('설정을 저장했어요');
    } catch (e: any) {
      setMsg(e.message || '설정 저장 실패');
    } finally {
      setBusy(false);
    }
  };

  const saveGlossary = async () => {
    setBusy(true);
    try {
      const res = await api.saveGlossary(glossaryText);
      setMsg(`용어 사전을 저장했어요 (치환 ${res.counts.exact} / 문맥 ${res.counts.context} / 유지 ${res.counts.keep})`);
    } catch (e: any) {
      setMsg(e.message || '사전 저장 실패');
    } finally {
      setBusy(false);
    }
  };

  const savePrompts = async () => {
    setBusy(true);
    try {
      await api.savePrompts(promptText, titlePromptText);
      setMsg('프롬프트 파일을 저장했어요');
    } catch (e: any) {
      setMsg(e.message || '프롬프트 저장 실패');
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
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <strong style={{ fontSize: 16, marginRight: 10 }}>설정 및 사전 관리</strong>
            <button type="button" className={`tab-btn ${tab === 'general' ? 'active' : ''}`} onClick={() => setTab('general')}>
              엔진 · 보관 · Ollama
            </button>
            <button type="button" className={`tab-btn ${tab === 'glossary' ? 'active' : ''}`} onClick={() => setTab('glossary')}>
              용어 사전 (glossary.txt)
            </button>
            <button type="button" className={`tab-btn ${tab === 'prompts' ? 'active' : ''}`} onClick={() => setTab('prompts')}>
              프롬프트 (prompt / title)
            </button>
          </div>
          <button type="button" onClick={onClose} style={{ padding: 6 }}>
            <X size={16} />
          </button>
        </div>

        <div className="scroll-area" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {msg && (
            <div style={{ padding: '8px 12px', borderRadius: 8, background: 'rgba(59, 130, 246, 0.14)', border: '1px solid #3b82f6' }}>
              {msg}
            </div>
          )}

          {tab === 'general' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'grid', gridTemplateColumns: '180px 1fr', gap: 10, alignItems: 'center' }}>
                <strong>공유 STT 모델</strong>
                <select
                  value={draft.selectedModel}
                  onChange={(e) => setDraft({ ...draft, selectedModel: e.target.value })}
                >
                  {modelCatalog.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>

                <strong>인식 언어 / 모드</strong>
                <div style={{ display: 'flex', gap: 8 }}>
                  <select value={draft.language} onChange={(e) => setDraft({ ...draft, language: e.target.value })}>
                    <option value="ko">한국어 (ko)</option>
                    <option value="auto">자동 감지 (auto)</option>
                  </select>
                  <select
                    value={draft.transcriptMode}
                    onChange={(e) => setDraft({ ...draft, transcriptMode: e.target.value })}
                  >
                    <option value="clean">정리 모드 (clean)</option>
                    <option value="verbatim">원문 그대로 (verbatim)</option>
                  </select>
                </div>

                <strong>일상 후처리 전략</strong>
                <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <input
                      type="checkbox"
                      checked={draft.simpleReplaceEnabled}
                      onChange={(e) => setDraft({ ...draft, simpleReplaceEnabled: e.target.checked })}
                    />
                    변환 시 0.1초 단순 치환 자동 실행
                  </label>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <input
                      type="checkbox"
                      checked={draft.postProcessEnabled}
                      onChange={(e) => setDraft({ ...draft, postProcessEnabled: e.target.checked })}
                    />
                    변환 시 로컬 Ollama 자동 실행
                  </label>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <input
                      type="checkbox"
                      checked={draft.autoTitleEnabled}
                      onChange={(e) => setDraft({ ...draft, autoTitleEnabled: e.target.checked })}
                    />
                    AI 제목 자동 작성
                  </label>
                </div>

                <strong>로컬 Ollama 서버/모델</strong>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                  <input
                    type="text"
                    value={draft.ollamaUrl}
                    onChange={(e) => setDraft({ ...draft, ollamaUrl: e.target.value })}
                    style={{ width: 200 }}
                  />
                  <select
                    value={draft.ollamaModel}
                    onChange={(e) => setDraft({ ...draft, ollamaModel: e.target.value })}
                    style={{ minWidth: 160 }}
                  >
                    {Array.from(new Set([draft.ollamaModel, ...ollamaModels])).map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={() =>
                      api.getOllamaModels().then((r) => {
                        setOllamaModels(r.models);
                        setOllamaStatus(r.message);
                      })
                    }
                  >
                    <RefreshCw size={13} /> 모델 확인
                  </button>
                  <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{ollamaStatus}</span>
                </div>

                <strong>오디오 보관 정책</strong>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                  <select
                    value={draft.archiveAudioPolicy}
                    onChange={(e) => setDraft({ ...draft, archiveAudioPolicy: e.target.value as any })}
                  >
                    <option value="keep_preview">경량 미리듣기 MP3 유지</option>
                    <option value="keep_source">원본 경로 그대로 유지</option>
                    <option value="delete_audio_keep_text">오래된 오디오 캐시만 정리 (텍스트 DB 유지)</option>
                  </select>
                  <input
                    type="number"
                    min={1}
                    max={365}
                    value={draft.daysLimit}
                    onChange={(e) => setDraft({ ...draft, daysLimit: Number(e.target.value) || 7 })}
                    style={{ width: 70 }}
                  />
                  <span>일 보관</span>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, marginLeft: 8 }}>
                    <input
                      type="checkbox"
                      checked={draft.keepRawBackup}
                      onChange={(e) => setDraft({ ...draft, keepRawBackup: e.target.checked })}
                    />
                    _raw 백업 저장
                  </label>
                </div>
              </div>

              <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 8 }}>
                <button type="button" className="primary" onClick={saveGeneral} disabled={busy}>
                  <Save size={14} /> 설정 저장 및 적용
                </button>
              </div>
            </div>
          )}

          {tab === 'glossary' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <textarea
                rows={18}
                value={glossaryText}
                onChange={(e) => setGlossaryText(e.target.value)}
                style={{ width: '100%', fontFamily: 'Consolas, monospace', lineHeight: 1.5 }}
              />
              <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                <button type="button" className="primary" onClick={saveGlossary} disabled={busy}>
                  <Save size={14} /> glossary.txt 저장
                </button>
              </div>
            </div>
          )}

          {tab === 'prompts' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <strong>자막 교정 프롬프트 (prompt.txt)</strong>
              <textarea rows={10} value={promptText} onChange={(e) => setPromptText(e.target.value)} />
              <strong>제목 작성 프롬프트 (title_prompt.txt)</strong>
              <textarea rows={8} value={titlePromptText} onChange={(e) => setTitlePromptText(e.target.value)} />
              <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                <button type="button" className="primary" onClick={savePrompts} disabled={busy}>
                  <Save size={14} /> 프롬프트 저장
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
