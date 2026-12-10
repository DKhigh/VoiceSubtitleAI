import {
  AppSettings,
  DaemonHealth,
  DiffResponse,
  EvalReport,
  EvalStatusResponse,
  ExportChunk,
  JobItem,
  LearnCandidate,
  ModelCatalogItem,
  RecordingDetail,
  RecordingSummary,
  SearchHit,
  SegmentItem,
  ValidationResponse,
} from './types';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `요청 오류 (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) msg = String(body.detail);
    } catch {
      const txt = await res.text();
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () =>
    jsonFetch<{ app: string; ready: boolean; daemon: DaemonHealth; modelCatalog: ModelCatalogItem[] }>('/api/health'),

  listRecordings: () => jsonFetch<{ recordings: RecordingSummary[] }>('/api/recordings'),
  getRecording: (id: number) => jsonFetch<RecordingDetail>(`/api/recordings/${id}`),
  renameRecording: (id: number, title: string) =>
    jsonFetch<RecordingDetail>(`/api/recordings/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    }),
  deleteRecording: (id: number) => jsonFetch<{ deleted: boolean }>(`/api/recordings/${id}`, { method: 'DELETE' }),

  updateSegment: (segmentId: number, edited_text: string) =>
    jsonFetch<{ segment: SegmentItem; learnCandidate: LearnCandidate | null }>(`/api/segments/${segmentId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ edited_text }),
    }),
  deleteSegment: (segmentId: number) =>
    jsonFetch<{ deleted: boolean }>(`/api/segments/${segmentId}`, { method: 'DELETE' }),

  getDiff: (id: number, onlyChanged = false) =>
    jsonFetch<DiffResponse>(`/api/recordings/${id}/diff?only_changed=${onlyChanged}`),

  saveToOutput: (id: number) =>
    jsonFetch<{ txtPath: string; srtPath: string; stem: string }>(`/api/recordings/${id}/export-to-output`, {
      method: 'POST',
    }),

  mergeSentences: (id: number) =>
    jsonFetch<{ beforeCount: number; afterCount: number; mergedCount: number; recording: RecordingDetail }>(
      `/api/recordings/${id}/merge-sentences`,
      { method: 'POST' },
    ),

  runSimpleReplace: (id: number) =>
    jsonFetch<{ changedCount: number; recording: RecordingDetail }>(`/api/recordings/${id}/simple-replace`, {
      method: 'POST',
    }),

  runOllamaPostprocess: (id: number) =>
    jsonFetch<{ message: string; changedCount: number; recording: RecordingDetail }>(
      `/api/recordings/${id}/ollama-postprocess`,
      { method: 'POST' },
    ),

  generateChaptersSummary: (id: number) =>
    jsonFetch<RecordingDetail>(`/api/recordings/${id}/chapters-summary`, { method: 'POST' }),

  search: (q: string) => jsonFetch<{ query: string; results: SearchHit[] }>(`/api/search?q=${encodeURIComponent(q)}`),

  listJobs: () => jsonFetch<{ jobs: JobItem[] }>('/api/jobs'),
  enqueueFiles: (files: FileList | File[], outputName = '') => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append('files', f));
    if (outputName.trim()) fd.append('output_name', outputName.trim());
    return jsonFetch<{ jobs: JobItem[] }>('/api/jobs', { method: 'POST', body: fd });
  },
  enqueuePaths: (paths: string[], output_name = '') =>
    jsonFetch<{ jobs: JobItem[] }>('/api/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paths, output_name }),
    }),
  cancelJob: (id: number) => jsonFetch<JobItem>(`/api/jobs/${id}/cancel`, { method: 'POST' }),
  retryJob: (id: number) => jsonFetch<JobItem>(`/api/jobs/${id}/retry`, { method: 'POST' }),
  deleteJob: (id: number) => jsonFetch<{ ok: boolean; deleted: number }>(`/api/jobs/${id}`, { method: 'DELETE' }),

  exportExternalAi: (id: number, chunk_size?: number) =>
    jsonFetch<{ chunks: ExportChunk[] }>(`/api/recordings/${id}/external-ai/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ chunk_size }),
    }),
  validateExternalAi: (id: number, expected_ids: number[], response_text: string) =>
    jsonFetch<ValidationResponse>(`/api/recordings/${id}/external-ai/validate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expected_ids, response_text }),
    }),
  applyExternalAi: (id: number, parsed_map: Record<string, string>) =>
    jsonFetch<{ changedCount: number; recording: RecordingDetail }>(`/api/recordings/${id}/external-ai/apply`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ parsed_map, edit_source: 'external_ai' }),
    }),

  getGlossary: () =>
    jsonFetch<{ path: string; content: string; counts: { exact: number; context: number; keep: number } }>(
      '/api/glossary',
    ),
  saveGlossary: (content: string) =>
    jsonFetch<{ saved: boolean; counts: { exact: number; context: number; keep: number } }>('/api/glossary', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content }),
    }),
  learnGlossary: (wrong: string, right: string, kind: 'exact' | 'context', recording_id?: number) =>
    jsonFetch<{ added: boolean; message: string; remainingCount: number }>('/api/glossary/learn', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ wrong, right, kind, recording_id }),
    }),
  applyWordBulk: (recordingId: number, wrong: string, right: string) =>
    jsonFetch<{ changedCount: number; recording: RecordingDetail }>(
      `/api/recordings/${recordingId}/glossary-apply-word`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ wrong, right }),
      },
    ),

  getPrompts: () =>
    jsonFetch<{ promptPath: string; titlePromptPath: string; promptText: string; titlePromptText: string }>(
      '/api/prompts',
    ),
  savePrompts: (prompt_text: string, title_prompt_text: string) =>
    jsonFetch<{ saved: boolean }>('/api/prompts', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt_text, title_prompt_text }),
    }),

  getOllamaModels: () =>
    jsonFetch<{ connected: boolean; models: string[]; message: string }>('/api/ollama/models'),

  getSettings: () => jsonFetch<AppSettings>('/api/settings'),
  saveSettings: (patch: Partial<AppSettings>) =>
    jsonFetch<AppSettings>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }),
  switchModel: (model_id: string) =>
    jsonFetch<{ status: string; modelId: string }>('/api/daemon/switch-model', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_id }),
    }),

  getEvalLatest: () => jsonFetch<EvalStatusResponse>('/api/eval/latest'),
  runEval: (params: {
    datasets: string[];
    samples_per_dataset: number;
    auto_advance: boolean;
    auto_apply_safe: boolean;
    cache_only: boolean;
  }) =>
    jsonFetch<{ started: boolean }>('/api/eval/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    }),
  applyEvalCandidates: (candidates: { wrong: string; right: string; kind?: string }[]) =>
    jsonFetch<{ appliedCount: number; report: EvalReport }>('/api/eval/apply-candidates', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidates }),
    }),
  registerGoldenSet: (recordingId: number) =>
    jsonFetch<{ saved: boolean; name: string; count: number }>(`/api/recordings/${recordingId}/register-golden`, {
      method: 'POST',
    }),
};

export function formatTimeShort(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}
