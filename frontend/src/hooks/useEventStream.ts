import { useEffect } from 'react';

export function useEventStream(onEvent: (eventType: string, data: any) => void) {
  useEffect(() => {
    const es = new EventSource('/api/events');
    es.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data);
        if (parsed?.type) {
          onEvent(parsed.type, parsed.data);
        }
      } catch {
        // ignore keepalive parse errors
      }
    };
    return () => {
      es.close();
    };
  }, [onEvent]);
}
