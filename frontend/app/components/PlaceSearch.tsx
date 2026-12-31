'use client';

import React, { useRef, useState } from 'react';
import { Search, Loader2, X } from 'lucide-react';
import { getJSON } from '../lib/api';

type Hit = { label: string; lat: number; lng: number; type?: string };

// Address or place search (California). Picking a result flies the map there and runs the point query.
export default function PlaceSearch({ onPick }: { onPick: (h: Hit) => void }) {
  const [q, setQ] = useState('');
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const seq = useRef(0);

  const run = (e?: React.FormEvent) => {
    e?.preventDefault();
    const s = q.trim();
    if (s.length < 2) return;
    // "37.42, -121.97" goes straight to the point
    const m = s.match(/^\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*$/);
    if (m) {
      const lat = parseFloat(m[1]), lng = parseFloat(m[2]);
      if (lat > 32 && lat < 42.5 && lng > -125 && lng < -114) {
        setHits(null);
        onPick({ label: s, lat, lng });
        return;
      }
    }
    const id = ++seq.current;
    setBusy(true);
    setErr(null);
    getJSON(`/api/geocode?q=${encodeURIComponent(s)}`)
      .then((d) => {
        if (id !== seq.current) return;
        const r: Hit[] = d.results || [];
        // go to the best match at once; other places with the same name stay listed to switch to
        if (r.length > 0) onPick(r[0]);
        setHits(r.length === 1 ? null : r);
      })
      .catch((e) => id === seq.current && setErr(String(e.message || e)))
      .finally(() => id === seq.current && setBusy(false));
  };

  return (
    <div id="place-search" className="w-full">
      <form onSubmit={run} className="flex items-center gap-2 px-3 py-2 rounded-xl bg-slate-950/90 border border-slate-700/80 shadow-2xl backdrop-blur">
        {busy ? <Loader2 className="w-4 h-4 text-slate-400 animate-spin shrink-0" /> : <Search className="w-4 h-4 text-slate-400 shrink-0" />}
        <input
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setHits(null);
          }}
          placeholder="Search an address or place in California"
          aria-label="Search an address or place"
          className="flex-1 min-w-0 bg-transparent text-sm text-slate-100 placeholder:text-slate-500 outline-none"
        />
        {q && (
          <button type="button" aria-label="Clear search" onClick={() => { setQ(''); setHits(null); setErr(null); }} className="p-0.5 text-slate-500 hover:text-slate-200 cursor-pointer">
            <X className="w-3.5 h-3.5" />
          </button>
        )}
      </form>
      {(hits || err) && (
        <div className="mt-1 rounded-xl bg-slate-950/95 border border-slate-700/80 shadow-2xl overflow-hidden text-sm">
          {err && <div className="px-3 py-2 text-rose-300">Search failed: {err}</div>}
          {hits && hits.length === 0 && <div className="px-3 py-2 text-slate-400">No match in California. Try a street address or a town name.</div>}
          {hits && hits.length > 1 && (
            <div className="flex items-center justify-between px-3 pt-1.5 pb-1 text-[10px] uppercase tracking-wider text-slate-500">
              <span>Showing the first match · other places</span>
              <button type="button" aria-label="Hide other matches" onClick={() => setHits(null)} className="p-0.5 hover:text-slate-200 cursor-pointer"><X className="w-3 h-3" /></button>
            </div>
          )}
          {hits?.map((h, i) => (
            <button
              key={i}
              onClick={() => {
                setHits(null);
                setQ(h.label);
                onPick(h);
              }}
              className={`w-full text-left px-3 py-2 hover:bg-slate-800/80 cursor-pointer border-t border-slate-800 ${i === 0 ? 'text-sky-300' : 'text-slate-200'}`}
            >
              {i === 0 && <span className="mr-1.5 text-[10px] text-sky-400">●</span>}
              {h.label}
              {h.type && <span className="ml-1.5 text-[10px] text-slate-500">{h.type}</span>}
            </button>
          ))}
          <div className="px-3 py-1 text-[9px] text-slate-500 border-t border-slate-800">Search by Esri World Geocoder</div>
        </div>
      )}
    </div>
  );
}
