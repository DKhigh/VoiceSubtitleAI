import React from 'react';
import { Pause, Play, RotateCcw, RotateCw, VolumeX } from 'lucide-react';
import { formatTimeShort } from '../api';
import { RecordingDetail } from '../types';

interface Props {
  recording: RecordingDetail;
  audioRef: React.RefObject<HTMLAudioElement | null>;
  currentTime: number;
  duration: number;
  isPlaying: boolean;
  playbackRate: number;
  onTimeUpdate: (t: number) => void;
  onPlayStateChange: (playing: boolean) => void;
  onLoadedMetadata: () => void;
  onTogglePlay: () => void;
  onSkip: (delta: number) => void;
  onRateChange: (rate: number) => void;
  onJumpSec: (sec: number) => void;
}

export const AudioPlayerBar: React.FC<Props> = ({
  recording,
  audioRef,
  currentTime,
  duration,
  isPlaying,
  playbackRate,
  onTimeUpdate,
  onPlayStateChange,
  onLoadedMetadata,
  onTogglePlay,
  onSkip,
  onRateChange,
  onJumpSec,
}) => {
  const hasAudio = recording.audio_status !== 'missing';
  const audioSrc = hasAudio ? `/api/recordings/${recording.id}/audio` : undefined;

  return (
    <div style={{ padding: '10px 18px', background: '#0e1627', borderBottom: '1px solid var(--border)' }}>
      {hasAudio ? (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <audio
            ref={audioRef}
            src={audioSrc}
            preload="metadata"
            onTimeUpdate={(e) => onTimeUpdate(e.currentTarget.currentTime)}
            onPlay={() => onPlayStateChange(true)}
            onPause={() => onPlayStateChange(false)}
            onLoadedMetadata={onLoadedMetadata}
          />
          <button type="button" className="primary" onClick={onTogglePlay} style={{ padding: '6px 12px' }}>
            {isPlaying ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <button type="button" onClick={() => onSkip(-5)} title="5초 뒤로">
            <RotateCcw size={14} /> 5초
          </button>
          <button type="button" onClick={() => onSkip(5)} title="5초 앞으로">
            5초 <RotateCw size={14} />
          </button>

          <input
            type="range"
            min={0}
            max={Math.max(duration || recording.duration_sec || 1, 1)}
            step={0.1}
            value={currentTime}
            onChange={(e) => onJumpSec(Number(e.target.value))}
            style={{ flex: 1, minWidth: 160, accentColor: '#3b82f6' }}
          />
          <span style={{ fontSize: 12, fontVariantNumeric: 'tabular-nums', color: 'var(--text-muted)' }}>
            {formatTimeShort(currentTime)} / {formatTimeShort(duration || recording.duration_sec)}
          </span>

          <select
            value={playbackRate}
            onChange={(e) => onRateChange(Number(e.target.value))}
            style={{ padding: '4px 8px', fontSize: 12 }}
            title="재생 속도"
          >
            {[0.75, 1, 1.25, 1.5, 2].map((r) => (
              <option key={r} value={r}>
                {r}x
              </option>
            ))}
          </select>
        </div>
      ) : (
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--text-muted)', fontSize: 13 }}>
          <VolumeX size={15} />
          <span>원본 오디오 파일이 만료되었거나 연결되어 있지 않아요. 자막 조회·편집·검색은 계속 사용할 수 있습니다.</span>
        </div>
      )}

      {recording.chapters && recording.chapters.length > 0 && (
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 8 }}>
          {recording.chapters.map((ch, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => onJumpSec(ch.start_sec)}
              style={{ padding: '3px 9px', fontSize: 12, background: '#172554', borderColor: '#1d4ed8' }}
            >
              <span>{formatTimeShort(ch.start_sec)}</span>
              <span>{ch.title}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
};
