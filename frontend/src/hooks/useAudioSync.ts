import { useCallback, useEffect, useRef, useState } from 'react';
import { SegmentItem } from '../types';

export function useAudioSync(
  activeRecordingId: number | null,
  segments: SegmentItem[],
  onSelectRecording: (recordingId: number) => void,
) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const pendingSeekRef = useRef<number | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1.0);

  const activeSegmentId = (() => {
    for (const s of segments) {
      if (currentTime >= s.start_sec && currentTime <= s.end_sec + 0.15) {
        return s.id;
      }
    }
    return null;
  })();

  const seekAndPlay = useCallback((sec: number) => {
    const el = audioRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, sec);
    el.play().catch(() => {});
  }, []);

  const jumpTo = useCallback(
    (recordingId: number, startSec: number) => {
      if (activeRecordingId === recordingId) {
        seekAndPlay(startSec);
      } else {
        pendingSeekRef.current = startSec;
        onSelectRecording(recordingId);
      }
    },
    [activeRecordingId, onSelectRecording, seekAndPlay],
  );

  const handleLoadedMetadata = useCallback(() => {
    const el = audioRef.current;
    if (!el) return;
    setDuration(el.duration || 0);
    el.playbackRate = playbackRate;
    if (pendingSeekRef.current !== null) {
      const target = pendingSeekRef.current;
      pendingSeekRef.current = null;
      el.currentTime = Math.max(0, target);
      el.play().catch(() => {});
    }
  }, [playbackRate]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  const togglePlay = useCallback(() => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {});
    } else {
      el.pause();
    }
  }, []);

  const skipBy = useCallback((deltaSec: number) => {
    const el = audioRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, el.currentTime + deltaSec);
  }, []);

  return {
    audioRef,
    currentTime,
    setCurrentTime,
    duration,
    isPlaying,
    setIsPlaying,
    playbackRate,
    setPlaybackRate,
    activeSegmentId,
    jumpTo,
    togglePlay,
    skipBy,
    handleLoadedMetadata,
  };
}
