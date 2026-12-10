import React, { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, FlaskConical, Play, RefreshCw, Sparkles, X } from 'lucide-react';
import { api } from '../api';
import { EvalStatusResponse } from '../types';

interface Props {
  isOpen: boolean;
  evalRefreshSignal: number;
  onClose: () => void;
}

export const EvalPanel: React.FC<Props> = ({ isOpen, evalRefreshSignal, onClose }) => {
  const [status, setStatus] = useState<EvalStatusResponse | null>(null);
  const [selectedDs, setSelectedDs] = useState<string[]>(['wildbench_creator', 'ksponspeech_talk', 'my_golden']);
  const [sampleCount, setSampleCount] = useState(25);
  const [autoAdvance, setAutoAdvance] = useState(false);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');

  const loadLatest = async () => {
    try {
      const res = await api.getEvalLatest();
      setStatus(res);
    } catch (e: any) {
      setMsg(e.message || '평가 결과 불러오기 실패');
    }
  };

  useEffect(() => {
    if (isOpen) loadLatest();
  }, [isOpen, evalRefreshSignal]);

  if (!isOpen) return null;

  const toggleDs = (key: string) => {
    setSelectedDs((prev) => (prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]));
  };

  const handleRun = async (cacheOnly: boolean) => {
    if (selectedDs.length === 0) return;
    setBusy(true);
    setMsg('');
    try {
      await api.runEval({
        datasets: selectedDs,
        samples_per_dataset: sampleCount,
        auto_advance: !cacheOnly && autoAdvance,
        auto_apply_safe: false,
        cache_only: cacheOnly,
      });
      await loadLatest();
    } catch (e: any) {
      setMsg(e.message || '평가 시작 실패');
    } finally {
      setBusy(false);
    }
  };

  const handleApplySafeCandidates = async () => {
    const safeList = (status?.report?.candidates || []).filter((c) => c.safe_to_auto_apply);
    if (safeList.length === 0) return;
    setBusy(true);
    setMsg('');
    try {
      const res = await api.applyEvalCandidates(safeList.map((c) => ({ wrong: c.wrong, right: c.right, kind: 'exact' })));
      setMsg(`오교정 0건으로 검증된 후보 ${res.appliedCount}개를 사전에 추가하고 즉시 재평가했어요`);
      await loadLatest();
    } catch (e: any) {
      setMsg(e.message || '후보 적용 실패');
    } finally {
      setBusy(false);
    }
  };

  const report = status?.report;
  const safeCandidates = (report?.candidates || []).filter((c) => c.safe_to_auto_apply);
  const specs = status?.datasetSpecs || {
    wildbench_creator: '실전 게임·유튜브·IT (Wildbench)',
    ksponspeech_talk: '일상 구어체·발음 흘림 (KsponSpeech)',
    my_golden: '내 게임·밈 정답 기준셋',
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
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <FlaskConical size={18} color="#60a5fa" />
            <strong style={{ fontSize: 16 }}>맞춤형 데이터셋 자동 평가 · 사전 개선</strong>
          </div>
          <button type="button" onClick={onClose} style={{ padding: 6 }}>
            <X size={16} />
          </button>
        </div>

        <div className="scroll-area" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ border: '1px solid var(--border)', borderRadius: 10, padding: 12, background: '#0d1422', display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', alignItems: 'center' }}>
              {Object.entries(specs).map(([k, label]) => (
                <label key={k} style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input type="checkbox" checked={selectedDs.includes(k)} onChange={() => toggleDs(k)} />
                  <span>{label}</span>
                </label>
              ))}
            </div>

            <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
              <span>공개 데이터셋 샘플 수</span>
              <input
                type="number"
                min={5}
                max={200}
                value={sampleCount}
                onChange={(e) => setSampleCount(Number(e.target.value) || 25)}
                style={{ width: 76 }}
              />
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                <input type="checkbox" checked={autoAdvance} onChange={(e) => setAutoAdvance(e.target.checked)} />
                다음 구간으로 넘기며 평가
              </label>
              <div style={{ flex: 1 }} />
              <button type="button" onClick={() => handleRun(true)} disabled={busy || status?.running}>
                <RefreshCw size={14} /> 캐시로 0.1초 재평가
              </button>
              <button type="button" className="primary" onClick={() => handleRun(false)} disabled={busy || status?.running}>
                <Play size={14} /> 새 샘플 평가 실행
              </button>
            </div>
          </div>

          {(status?.running || status?.statusMessage || msg) && (
            <div style={{ padding: '9px 12px', borderRadius: 8, background: 'rgba(59, 130, 246, 0.14)', border: '1px solid #3b82f6' }}>
              {msg || status?.statusMessage}
            </div>
          )}

          {report ? (
            <>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 10 }}>
                <div style={{ padding: 12, borderRadius: 10, background: 'var(--bg-elev)', border: '1px solid var(--border)' }}>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>전체 평가 문장</div>
                  <div style={{ fontSize: 18, fontWeight: 700, marginTop: 4 }}>{report.overall.count}개</div>
                </div>
                <div style={{ padding: 12, borderRadius: 10, background: 'var(--bg-elev)', border: '1px solid var(--border)' }}>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>오류율 (원본 → 치환 후)</div>
                  <div style={{ fontSize: 18, fontWeight: 700, marginTop: 4, color: '#60a5fa' }}>
                    {report.overall.raw_cer_nospace_pct}% → {report.overall.post_cer_nospace_pct}%
                  </div>
                </div>
                <div style={{ padding: 12, borderRadius: 10, background: 'var(--bg-elev)', border: '1px solid var(--border)' }}>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>개선된 문장</div>
                  <div style={{ fontSize: 18, fontWeight: 700, marginTop: 4, color: '#4ade80' }}>{report.overall.improved_count}개</div>
                </div>
                <div style={{ padding: 12, borderRadius: 10, background: 'var(--bg-elev)', border: '1px solid var(--border)' }}>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>오교정 경고</div>
                  <div
                    style={{
                      fontSize: 18,
                      fontWeight: 700,
                      marginTop: 4,
                      color: report.overall.regressed_count > 0 ? '#f87171' : '#4ade80',
                    }}
                  >
                    {report.overall.regressed_count}건
                  </div>
                </div>
              </div>

              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid var(--border)', textAlign: 'left', color: 'var(--text-muted)' }}>
                    <th style={{ padding: 8 }}>데이터셋</th>
                    <th style={{ padding: 8 }}>문장 수</th>
                    <th style={{ padding: 8 }}>원본 오류율</th>
                    <th style={{ padding: 8 }}>치환 후 오류율</th>
                    <th style={{ padding: 8 }}>개선</th>
                    <th style={{ padding: 8 }}>오교정</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(report.per_dataset).map(([dk, st]) => (
                    <tr key={dk} style={{ borderBottom: '1px solid var(--border)' }}>
                      <td style={{ padding: 8, fontWeight: 600 }}>{st.label}</td>
                      <td style={{ padding: 8 }}>{st.count}</td>
                      <td style={{ padding: 8 }}>{st.raw_cer_nospace_pct}%</td>
                      <td style={{ padding: 8, color: '#60a5fa', fontWeight: 600 }}>{st.post_cer_nospace_pct}%</td>
                      <td style={{ padding: 8, color: '#4ade80' }}>{st.improved_count}</td>
                      <td style={{ padding: 8, color: st.regressed_count > 0 ? '#f87171' : '#4ade80' }}>{st.regressed_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              <div style={{ border: '1px solid var(--border)', borderRadius: 10, padding: 12, background: '#0d1422' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <strong>검증된 자동 치환 후보 ({safeCandidates.length}건)</strong>
                  <button
                    type="button"
                    className="primary"
                    disabled={busy || safeCandidates.length === 0}
                    onClick={handleApplySafeCandidates}
                  >
                    <Sparkles size={14} /> 검증된 후보 사전에 적용
                  </button>
                </div>
                {report.candidates.length === 0 ? (
                  <div style={{ color: 'var(--text-muted)' }}>아직 새로 제안할 반복 오인식 후보가 없어요</div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 200, overflowY: 'auto' }}>
                    {report.candidates.map((c, i) => (
                      <div
                        key={i}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          padding: '6px 10px',
                          borderRadius: 6,
                          background: 'var(--bg-elev)',
                          border: `1px solid ${c.safe_to_auto_apply ? '#1d4ed8' : 'var(--border)'}`,
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          {c.safe_to_auto_apply ? (
                            <CheckCircle2 size={14} color="#4ade80" />
                          ) : (
                            <AlertTriangle size={14} color="#f59e0b" />
                          )}
                          <strong>
                            {c.wrong} → {c.right}
                          </strong>
                        </div>
                        <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                          출현 {c.count}회 · 오류 {c.net_err_reduced}자 감소 · 오교정 {c.regression_hits}건
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {report.regressed_samples.length > 0 && (
                <div style={{ border: '1px solid #7f1d1d', borderRadius: 10, padding: 12, background: 'rgba(239, 68, 68, 0.08)' }}>
                  <strong style={{ color: '#fca5a5', display: 'block', marginBottom: 8 }}>오교정 주의 문장</strong>
                  {report.regressed_samples.map((r, idx) => (
                    <div key={idx} style={{ fontSize: 12, marginBottom: 6 }}>
                      <div>정답: {r.ref_text}</div>
                      <div style={{ color: '#fca5a5' }}>치환 후: {r.post_hyp}</div>
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : (
            <div style={{ padding: 28, textAlign: 'center', color: 'var(--text-muted)' }}>
              아직 저장된 자동 평가 리포트가 없어요. 위 버튼으로 첫 평가를 실행해 보세요
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
