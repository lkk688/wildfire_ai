'use client';

// The ForgeNGI AI assistant, embedded as an iframe from forgengi.org. Sign-in, access and the conversation all stay
// inside that window: this page never sees a token or the chat. It tells the window what the map shows
// (forgengi:context) and asks it to run one of this site's tools for the signed-in user (forgengi:call).
import { useCallback, useEffect, useRef, useState } from 'react';

// Build-time only; anything other than forgengi.org is for a local assistant on a developer machine.
export const ASSISTANT_ORIGIN = (process.env.NEXT_PUBLIC_ASSISTANT_ORIGIN || 'https://forgengi.org').replace(/\/$/, '');
export const ASSISTANT_URL = `${ASSISTANT_ORIGIN}/embed/assistant?service=hazard`;

export type AssistantState = 'not_opened' | 'loading' | 'signed_out' | 'no_access' | 'unavailable' | 'ready';
const STATES: AssistantState[] = ['loading', 'signed_out', 'no_access', 'unavailable', 'ready'];
export type AssistantContext = { label: string; data: Record<string, unknown> } | null;
export type ToolBody = { ok: boolean; data?: unknown; brief?: unknown; sources?: unknown[]; notes?: string; error?: { code: string; message: string } };
export type CallResult = { status: number; body: ToolBody };

const CONTEXT_DATA_MAX = 800;   // characters of JSON the window accepts in context.data
const LABEL_MAX = 120;

export function useAssistant() {
  const frameRef = useRef<HTMLIFrameElement | null>(null);
  const [open, setOpen] = useState(false);
  const [mounted, setMounted] = useState(false);   // the iframe is loaded on first open, then only hidden
  const [state, setState] = useState<AssistantState>('not_opened');
  const [tools, setTools] = useState<string[]>([]);
  const waiting = useRef(new Map<string, (r: CallResult) => void>());
  const context = useRef<AssistantContext>(null);
  const sentContext = useRef<string | undefined>(undefined);

  const send = useCallback((m: Record<string, unknown>) => {
    const w = frameRef.current?.contentWindow;
    if (w) w.postMessage(m, ASSISTANT_ORIGIN); // never '*'
    return Boolean(w);
  }, []);

  const pushContext = useCallback(
    (force = false) => {
      const j = JSON.stringify(context.current);
      if (!force && j === sentContext.current) return;
      if (send({ type: 'forgengi:context', context: context.current })) sentContext.current = j;
    },
    [send],
  );

  useEffect(() => {
    const onMessage = (e: MessageEvent) => {
      if (e.origin !== ASSISTANT_ORIGIN || !frameRef.current || e.source !== frameRef.current.contentWindow) return;
      const d = e.data;
      if (!d || typeof d !== 'object' || typeof d.type !== 'string') return;
      if (d.type === 'forgengi:state') {
        setState(STATES.includes(d.state) ? d.state : 'unavailable');
        setTools(Array.isArray(d.tools) ? d.tools.filter((t: unknown) => typeof t === 'string') : []);
        pushContext(true); // the window may have started after the last context was sent
      } else if (d.type === 'forgengi:result' && typeof d.id === 'string') {
        const done = waiting.current.get(d.id);
        if (done) {
          waiting.current.delete(d.id);
          done({ status: Number(d.status) || 0, body: d.body && typeof d.body === 'object' ? d.body : { ok: false } });
        }
      }
    };
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [pushContext]);

  const show = useCallback(() => {
    setMounted(true);
    setOpen(true);
    setState((s) => (s === 'not_opened' ? 'loading' : s));
  }, []);

  const onFrameLoad = useCallback(() => {
    send({ type: 'forgengi:hello' });
  }, [send]);

  // Replaces what the window knows about the page; sent now if the window is there, else when it says hello.
  const setContext = useCallback(
    (c: AssistantContext) => {
      context.current = c ? fitContext(c) : null;
      pushContext();
    },
    [pushContext],
  );

  const call = useCallback(
    (tool: string, params: Record<string, unknown>, timeoutMs = 150_000) =>
      new Promise<CallResult>((resolve) => {
        const id = crypto.randomUUID();
        const timer = window.setTimeout(() => {
          if (waiting.current.delete(id)) resolve({ status: 504, body: { ok: false, error: { code: 'timeout', message: 'The assistant did not answer in time. Try again.' } } });
        }, timeoutMs);
        waiting.current.set(id, (r) => {
          window.clearTimeout(timer);
          resolve(r);
        });
        if (!send({ type: 'forgengi:call', id, tool, params })) {
          waiting.current.delete(id);
          window.clearTimeout(timer);
          resolve({ status: 0, body: { ok: false, error: { code: 'unavailable', message: 'Open the AI assistant first.' } } });
        }
      }),
    [send],
  );

  return { frameRef, open, setOpen, show, mounted, state, tools, onFrameLoad, setContext, call };
}

export type Assistant = ReturnType<typeof useAssistant>;

// Keep the label and the data within what the window accepts: drop optional keys, then shorten the layer list.
function fitContext(c: { label: string; data: Record<string, unknown> }) {
  const label = c.label.slice(0, LABEL_MAX) || 'Map';
  const data: Record<string, unknown> = { ...c.data };
  const fits = () => JSON.stringify(data).length <= CONTEXT_DATA_MAX;
  const shorten = (keep: number) => {
    while (!fits() && Array.isArray(data.layers) && (data.layers as unknown[]).length > keep)
      data.layers = (data.layers as unknown[]).slice(0, -1);
  };
  shorten(4);
  if (!fits()) delete data.fire_simulation;
  shorten(0);
  if (!fits()) delete data.selected;
  return { label, data: fits() ? data : { center: data.center, zoom: data.zoom } };
}

// What the window should say when a sign-in tool is asked for and the window is not ready.
export function notReadyMessage(state: AssistantState, tools: string[], tool: string): string | null {
  if (state === 'ready') return tools.includes(tool) ? null : 'This tool is not available in the AI assistant right now.';
  if (state === 'signed_out') return 'Sign in to ForgeNGI in the AI assistant window, then press again.';
  if (state === 'no_access') return 'Your ForgeNGI account does not have access to this tool.';
  if (state === 'unavailable') return 'The AI assistant is not available right now. Try again later.';
  return 'Opening the AI assistant: sign in there, then press again.';
}
