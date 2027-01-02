'use client';

import React from 'react';
import { Flame, X } from 'lucide-react';
import type { FeatureCollection, Geometry } from 'geojson';

// What fire_spread returns (the fields shown here); isochrones are one perimeter per hour.
export type FireSpreadData = {
  isochrones?: FeatureCollection<Geometry, { hours?: number; area_ha?: number }>;
  burned_area_ha?: number;
  buildings_exposed?: number;
  flame_length_m?: { median?: number; p90?: number };
  crown_fire_share?: { torching?: number; active?: number };
  weather?: { wind_ms_10m?: number; wind_from_deg?: number; rh_min_pct?: number; fm100_pct?: number; defaults_used_for?: string[] };
  hourly?: { hours: number; area_ha: number }[];
};
export type FireSim = { lat: number; lng: number; hours: number; data: FireSpreadData };

const fmt = (v: unknown, d = 0) =>
  v === null || v === undefined || Number.isNaN(Number(v)) ? '—' : Number(v).toLocaleString(undefined, { maximumFractionDigits: d });

// Summary of a simulated fire drawn on the map (fire_spread via the AI assistant). Always says it is a scenario.
export default function FireSimPanel({ sim, onClear }: { sim: FireSim; onClear: () => void }) {
  const d = sim.data;
  const w = d.weather || {};
  const fl = d.flame_length_m || {};
  const cr = d.crown_fire_share || {};
  const hourly = d.hourly || [];
  return (
    <div
      id="fire-sim-panel"
      className="absolute z-[560] left-2 right-2 bottom-[76px] md:right-auto md:left-3 md:bottom-[112px] md:w-[300px] bg-slate-900/95 backdrop-blur rounded-2xl p-3 border border-orange-500/40 shadow-2xl text-xs text-slate-200 space-y-1.5"
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 font-bold text-slate-100">
          <Flame className="w-4 h-4 text-orange-400" /> Simulated fire, {fmt(sim.hours, 1)} h
        </div>
        <button id="fire-sim-clear" onClick={onClear} aria-label="Remove the simulated fire" className="p-1 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800 cursor-pointer">
          <X className="w-3.5 h-3.5" />
        </button>
      </div>
      <div id="fire-sim-scenario" className="px-2 py-1 rounded-lg bg-amber-500/15 border border-amber-500/40 text-amber-200 font-semibold">
        Planning scenario, not a forecast
      </div>
      <div>
        From {sim.lat.toFixed(4)}, {sim.lng.toFixed(4)}: <b>{fmt(d.burned_area_ha)} ha</b> burned
        {d.buildings_exposed !== undefined && <> · {fmt(d.buildings_exposed)} buildings exposed</>}
      </div>
      <div className="hidden md:block text-slate-400">
        Flame length median {fmt(fl.median, 1)} m (p90 {fmt(fl.p90, 1)} m)
        {cr.torching !== undefined && <> · crown fire {fmt((cr.torching || 0) * 100)}% torching, {fmt((cr.active || 0) * 100)}% active</>}
      </div>
      <div className="hidden md:block text-slate-400">
        Wind {fmt(w.wind_ms_10m, 1)} m/s from {fmt(w.wind_from_deg)}° · min RH {fmt(w.rh_min_pct)}% · 100-h moisture {fmt(w.fm100_pct, 1)}%
        {Array.isArray(w.defaults_used_for) && w.defaults_used_for.length > 0 && <> (typical fire-weather day here)</>}
      </div>
      {hourly.length > 1 && (
        <div className="flex items-center gap-1 flex-wrap text-[10px] text-slate-400">
          {hourly.map((h, i) => (
            <span key={h.hours} className="inline-flex items-center gap-1">
              <span className="inline-block w-2.5 h-2.5 rounded-sm" style={{ background: hourColor(i, hourly.length) }} />
              {fmt(h.hours, 1)} h
            </span>
          ))}
        </div>
      )}
      <div className="hidden md:block text-[10px] text-slate-500">
        30 m LANDFIRE fuels, Rothermel spread, uniform wind, no spotting or firefighting. Runs through the ForgeNGI AI assistant.
      </div>
    </div>
  );
}

// Early hours light yellow, late hours dark red; shared with the map drawing.
const RAMP = ['#fde047', '#fbbf24', '#f59e0b', '#ea580c', '#dc2626', '#991b1b'];
export function hourColor(i: number, n: number) {
  if (n <= 1) return RAMP[3];
  return RAMP[Math.round((i / (n - 1)) * (RAMP.length - 1))];
}
