'use client';

import React from 'react';
import { Sparkles, X } from 'lucide-react';
import { ASSISTANT_URL, type Assistant } from '../lib/assistant';

// The ForgeNGI assistant window. The iframe is created on first open and afterwards only hidden, so an answer being
// written is not cut off. No sandbox attribute: the window needs its own storage for the sign-in.
export default function AssistantPanel({ assistant }: { assistant: Assistant }) {
  const { open, setOpen, mounted, frameRef, onFrameLoad } = assistant;
  if (!mounted) return null;
  return (
    <div
      id="assistant-panel"
      className={`${open ? 'flex' : 'hidden'} fixed inset-0 z-[1700] flex-col bg-slate-950 md:inset-auto md:top-16 md:right-4 md:bottom-4 md:w-[420px] md:rounded-2xl md:border md:border-slate-700/80 md:shadow-2xl overflow-hidden`}
      aria-hidden={!open}
    >
      <div className="flex items-center justify-between px-3 py-2 border-b border-slate-800 bg-slate-900">
        <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
          <Sparkles className="w-4 h-4 text-amber-300" /> AI assistant
          <span className="text-[10px] font-normal text-slate-400">by ForgeNGI</span>
        </div>
        <button
          id="assistant-close"
          onClick={() => setOpen(false)}
          aria-label="Close the AI assistant"
          className="p-1.5 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800 cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>
      <iframe
        ref={frameRef}
        id="assistant-frame"
        title="AI assistant"
        src={ASSISTANT_URL}
        onLoad={onFrameLoad}
        allow="clipboard-write"
        className="flex-1 w-full border-0 bg-white"
      />
    </div>
  );
}
