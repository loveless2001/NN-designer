import type { WsEvent } from "./types";

/** GET when no body is given, POST JSON otherwise. Throws with the server's message. */
export async function api<T>(path: string, body?: unknown): Promise<T> {
  const init: RequestInit =
    body === undefined
      ? {}
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error((data as { error?: string }).error || `${res.status} ${res.statusText}`);
  return data as T;
}

/** Live workspace events (edits by the agent or other tabs). Returns an unsubscribe function. */
export function subscribe(onEvent: (e: WsEvent) => void, onStatus: (live: boolean) => void): () => void {
  const source = new EventSource("/api/events");
  source.onopen = () => onStatus(true);
  source.onerror = () => onStatus(false);
  source.onmessage = (m) => {
    try {
      onEvent(JSON.parse(m.data) as WsEvent);
    } catch {
      /* ignore malformed events */
    }
  };
  return () => source.close();
}
