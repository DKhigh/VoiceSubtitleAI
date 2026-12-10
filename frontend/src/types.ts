export interface ChapterItem {
  start_sec: number;
  title: string;
}

export interface SegmentItem {
  id: number;
  recording_id: number;
  seq_index: number;
  track_index: number;
  speaker_label: string;
  start_sec: number;
  end_sec: number;
  raw_text: string;
  edited_text: string;
  edit_source: string;
  is_hallucination: number;
}

export interface RecordingSummary {
  id: number;
  title: string;
  source_filename: string;
  source_path: string | null;
  preview_path: string | null;
  audio_status: 'available' | 'preview_only' | 'missing';
  duration_sec: number;
  track_count: number;
  model_id: string;
  summary_md: string;
  chapters: ChapterItem[];
  segment_count?: number;
  created_at: string;
  updated_at: string;
}

export interface RecordingDetail extends RecordingSummary {
  segments: SegmentItem[];
}

export interface JobItem {
  id: number;
  source_path: string;
  output_name: string;
  language: string;
  transcript_mode: string;
  recording_id: number | null;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  total_chunks: number;
  completed_chunks: number;
  stage_message: string;
  error_message: string;
  created_at: string;
  updated_at: string;
}

export interface SearchHit {
  id: number;
  recording_id: number;
  recording_title: string;
  audio_status: string;
  seq_index: number;
  speaker_label: string;
  start_sec: number;
  end_sec: number;
  edited_text: string;
  snippet_html: string;
}

export interface DiffToken {
  op: 'equal' | 'insert' | 'delete';
  text: string;
}

export interface DiffItem {
  id: number;
  seq_index: number;
  start_sec: number;
  end_sec: number;
  speaker_label: string;
  raw_text: string;
  edited_text: string;
  edit_source: string;
  changed: boolean;
  tokens: DiffToken[];
}

export interface DiffResponse {
  totalSegments: number;
  changedSegments: number;
  items: DiffItem[];
}

export interface ExportChunk {
  chunk_index: number;
  expected_ids: number[];
  prompt_text: string;
}

export interface ValidationResponse {
  ok: boolean;
  parsed_map: Record<string, string>;
  missing_ids: number[];
  extra_ids: number[];
  duplicate_ids: number[];
  bad_lines: { line: number; text: string }[];
  suspicious_ids: number[];
  error_summary: string;
  retry_prompt: string;
  original_slice: Record<string, string>;
}

export interface LearnCandidate {
  wrong: string;
  right: string;
  remainingCount: number;
  segmentId?: number;
}

export interface DaemonHealth {
  ready: boolean;
  status: string;
  backend?: string;
  device?: string;
  batchSize?: number;
  activeModel?: string;
  modelId?: string;
  vramAllocatedMb?: number;
  pttPending?: number;
  subtitlePending?: number;
  activeClients?: string[];
  loadingMessage?: string;
  gpuName?: string;
}

export interface ModelCatalogItem {
  id: string;
  label: string;
  shortName: string;
}

export interface AppSettings {
  ruleType: 'days' | 'count';
  daysLimit: number;
  maxPairs: number;
  autoDeleteOnStart: boolean;
  selectedModel: string;
  simpleReplaceEnabled: boolean;
  postProcessEnabled: boolean;
  autoTitleEnabled: boolean;
  ollamaUrl: string;
  ollamaModel: string;
  keepRawBackup: boolean;
  glossaryPath: string;
  promptPath: string;
  titlePromptPath: string;
  sttDaemonUrl: string;
  watchFolders: string[];
  watchEnabled: boolean;
  archiveAudioPolicy: 'keep_preview' | 'keep_source' | 'delete_audio_keep_text';
  externalAiChunkSize: number;
  language: string;
  transcriptMode: string;
}

export interface EvalDatasetStat {
  label: string;
  count: number;
  raw_cer_nospace_pct: number;
  post_cer_nospace_pct: number;
  raw_cer_spaced_pct: number;
  post_cer_spaced_pct: number;
  improved_count: number;
  regressed_count: number;
  changed_count: number;
  spacing_only_count: number;
}

export interface EvalCandidate {
  wrong: string;
  right: string;
  count: number;
  phonetic_dist: number;
  improved_hits: number;
  regression_hits: number;
  net_err_reduced: number;
  safe_to_auto_apply: boolean;
  datasets: string[];
  examples: string[];
}

export interface EvalReport {
  generated_at: string;
  model_id: string;
  datasets: string[];
  offsets: Record<string, number>;
  overall: EvalDatasetStat;
  per_dataset: Record<string, EvalDatasetStat>;
  candidates: EvalCandidate[];
  auto_applied_rules: { wrong: string; right: string }[];
  regressed_samples: { dataset_key: string; sample_id: string; ref_text: string; raw_hyp: string; post_hyp: string }[];
  improved_examples: { dataset_key: string; sample_id: string; ref_text: string; raw_hyp: string; post_hyp: string }[];
}

export interface EvalStatusResponse {
  running: boolean;
  statusMessage: string;
  report: EvalReport | null;
  offsets: Record<string, number>;
  datasetSpecs: Record<string, string>;
  customSets: { file: string; name: string; count: number }[];
}
