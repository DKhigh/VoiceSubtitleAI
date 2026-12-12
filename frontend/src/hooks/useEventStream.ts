import { useEffect } from 'react';

export function useEventStream(onEvent: (eventType: string, data: any) => void) {
  useEffect(() => {
    const tabId = `tab-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const es = new EventSource(`/api/events?tab_id=${encodeURIComponent(tabId)}`);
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

    let closed = false;
    const notifyTabClose = () => {
      if (closed) return;
      closed = true;
      try {
        es.close();
      } catch {
        // ignore
      }
      const closeUrl = `/api/tab-close?tab_id=${encodeURIComponent(tabId)}`;
      if (typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
        navigator.sendBeacon(closeUrl);
      } else {
        try {
          fetch(closeUrl, { method: 'POST', keepalive: true });
        } catch {
          // ignore
        }
      }
    };

    window.addEventListener('pagehide', notifyTabClose);
    window.addEventListener('beforeunload', notifyTabClose);

    return () => {
      window.removeEventListener('pagehide', notifyTabClose);
      window.removeEventListener('beforeunload', notifyTabClose);
      es.close();
    };
  }, [onEvent]);
}
