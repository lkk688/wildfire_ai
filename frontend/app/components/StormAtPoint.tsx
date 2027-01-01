'use client';

import React, { useEffect, useState } from 'react';
import { CloudRain, Loader2 } from 'lucide-react';
import { getJSON } from '../lib/api';

// Storm hazards at and around the clicked point (backend/storm.py: MRMS rain, NWS alerts, NWPS gauges, CHP incidents,
// Caltrans closures, NOAA tides, FEMA flood zone; backend/debris_flow.py: USGS burn-scar debris-flow basins)
const CAT: Record<string, { label: string; color: string }> = {
  major: { label: 'major flooding', color: '#e879f9' },
  moderate: { label: 'moderate flooding', color: '#f87171' },
  minor: { label: 'minor flooding', color: '#fb923c' },
  action: { label: 'action stage', color: '#facc15' },
  no_flooding: { label: 'no flooding', color: '#4ade80' },
  unknown: { label: 'no flood stages', color: '#94a3b8' },
};
const when = (v?: string | null) =>
  v ? new Date(v).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) : '—';
// A source that did not answer: a plain sentence for the reader, the technical error on hover.
function Unavailable({ err }: { err: string }) {
  return (
    <span title={err} className="text-slate-400">
      Not available right now (the source did not answer). Try again in a minute.
    </span>
  );
}
const inch = (v: number | null | undefined) => (v == null ? '—' : `${v.toFixed(2)} in`);
const ft = (v: number | null | undefined) => (v == null ? '—' : `${v.toFixed(1)} ft`);
const HAZ: Record<string, string> = { High: '#f87171', Moderate: '#fb923c', Low: '#facc15' };

export default function StormAtPoint({ lat, lng }: { lat: number; lng: number }) {
  const [d, setD] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let alive = true; // remounted (key) for each new point
    getJSON(`/api/storm/point?lat=${lat}&lng=${lng}&radius_km=10`)
      .then((r) => alive && setD(r.storm))
      .catch((e) => alive && setErr(String(e.message || e)));
    return () => {
      alive = false;
    };
  }, [lat, lng]);

  const box = 'p-2.5 rounded-xl bg-slate-900/50 border border-slate-800 text-xs';
  const head = (
    <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-400 mb-1">
      <CloudRain className="w-3.5 h-3.5 text-blue-400" /> Storm &amp; flood around this point (live)
    </div>
  );
  if (err) return <div id="storm-point" className={box}>{head}<div className="text-rose-400">{err}</div></div>;
  if (!d)
    return (
      <div id="storm-point" className={box}>
        {head}
        <div className="flex items-center gap-1.5 text-slate-400"><Loader2 className="w-3 h-3 animate-spin" /> Checking rain, rivers, coast, roads, flood zones and alerts…</div>
      </div>
    );

  const rain = d.rain_in || {};
  const alerts: any[] = d.alerts || [];
  const flooding: any[] = d.gauges_flooding_nearby || [];
  const nearest: any[] = d.nearest_gauges || [];
  const roads: any[] = d.road_incidents_nearby || [];
  const byKind = roads.reduce((m: Record<string, number>, r) => ({ ...m, [r.label]: (m[r.label] || 0) + 1 }), {});
  const fema = d.fema_flood_zone;
  const df = d.debris_flow;
  const basin = df?.basin;
  const tides: any[] = d.tide_stations_nearby || [];
  // one closure is often logged per direction or ramp: group identical entries
  const ct: any[] = Object.values(
    (d.caltrans_nearby || []).reduce((m: Record<string, any>, c: any) => {
      const k = `${c.label}|${c.route}`;
      m[k] = m[k] ? { ...m[k], n: m[k].n + 1 } : { ...c, n: 1 };
      return m;
    }, {}),
  );

  return (
    <div id="storm-point" className={`${box} space-y-2`}>
      {head}
      <div>
        <div className="text-[10px] text-slate-500 mb-0.5">Rain fallen here (radar + gauges){rain.valid_utc ? `, to ${when(rain.valid_utc)}` : ''}</div>
        <div className="grid grid-cols-4 gap-1 text-center">
          {(['1h', '6h', '24h', '72h'] as const).map((k) => (
            <div key={k} className="rounded-lg bg-slate-950/60 border border-slate-800 py-1">
              <div className="text-[9px] text-slate-500">past {k}</div>
              <div className="font-semibold text-slate-100">{inch(rain[k])}</div>
            </div>
          ))}
        </div>
      </div>

      <div>
        <div className="text-[10px] text-slate-500 mb-0.5">NWS alerts in effect here</div>
        {alerts.length ? (
          alerts.map((a, i) => (
            <div key={i} className="text-amber-200">
              <b>{a.event}</b> <span className="text-slate-400">until {when(a.ends)}</span>
            </div>
          ))
        ) : (
          <div className="text-slate-400">{d.alerts_error ? <Unavailable err={d.alerts_error} /> : 'None'}</div>
        )}
      </div>

      {basin && (
        <div className="rounded-lg border border-fuchsia-500/40 bg-fuchsia-500/10 p-2">
          <div className="text-[10px] text-fuchsia-300 mb-0.5">Burn scar: debris-flow hazard (USGS)</div>
          <div className="text-slate-200">
            In the <b>{basin.fire}</b> burn area (fire began {basin.fire_start}). Hazard{' '}
            <b style={{ color: HAZ[basin.hazard_label] }}>{basin.hazard_label}</b> for a {basin.design_i15} mm/h burst (likelihood{' '}
            {basin.p != null ? Math.round(basin.p * 100) : '—'}%).
          </div>
          <div className="text-slate-300">
            50% chance of a debris flow at a 15-min rate of {basin.i15_50 != null ? `${(basin.i15_50 / 25.4).toFixed(2)} in/h` : '—'}
            {basin.r60_50 != null ? ` or ${(basin.r60_50 / 25.4).toFixed(2)} in within an hour` : ''}. Past hour:{' '}
            <b>{basin.rain1h_mm != null ? `${(basin.rain1h_mm / 25.4).toFixed(2)} in` : '—'}</b>
            {basin.over_r60_50 && <b className="text-fuchsia-300"> (above the threshold)</b>}.
          </div>
          <div className="text-[10px] text-slate-400">Short bursts trigger debris flows; follow evacuation orders.</div>
        </div>
      )}
      {!basin && df?.nearest_burn_area && (
        <div className="text-slate-300">
          <span className="text-[10px] text-slate-500">Burn scar nearby: </span>
          {df.nearest_burn_area.fire} burn area {df.nearest_burn_area.km} km away (USGS debris-flow assessment); turn on the
          debris-flow layer to see its basins.
        </div>
      )}

      <div>
        <div className="text-[10px] text-slate-500 mb-0.5">FEMA flood zone here</div>
        {fema ? (
          <div className={fema.sfha ? 'text-cyan-300' : 'text-slate-300'}>
            {fema.zone ? <b>Zone {fema.zone}: </b> : null}
            {fema.label}
            {fema.base_flood_elevation_ft != null ? ` (base flood elevation ${fema.base_flood_elevation_ft} ft)` : ''}
          </div>
        ) : (
          <div className="text-slate-400">{d.fema_error ? <Unavailable err={d.fema_error} /> : '—'}</div>
        )}
      </div>

      <div>
        <div className="text-[10px] text-slate-500 mb-0.5">Rivers and tide gauges</div>
        {flooding.length ? (
          flooding.slice(0, 5).map((g) => (
            <div key={g.lid} className="flex justify-between gap-2">
              <a href={g.url} target="_blank" rel="noopener noreferrer" className="text-slate-200 underline decoration-slate-600 truncate">{g.name}</a>
              <span className="shrink-0" style={{ color: CAT[g.worst_category]?.color }}>{CAT[g.worst_category]?.label} · {g.km} km</span>
            </div>
          ))
        ) : (
          <div className="text-slate-400">
            {d.gauges_error ? <Unavailable err={d.gauges_error} /> : `No gauge within ${3 * d.radius_km} km at or near flood stage.`}
            {nearest.length > 0 && !d.gauges_error && (
              <span> Nearest: {nearest.slice(0, 2).map((g) => `${g.name} (${g.km} km, ${CAT[g.worst_category]?.label})`).join('; ')}.</span>
            )}
          </div>
        )}
      </div>

      <div>
        <div className="text-[10px] text-slate-500 mb-0.5">Road incidents within {d.radius_km} km (CHP)</div>
        {roads.length ? (
          <>
            <div className="text-slate-300 mb-0.5">{Object.entries(byKind).map(([k, n]) => `${n} ${k.toLowerCase()}`).join(' · ')}</div>
            {roads.slice(0, 5).map((r, i) => (
              <div key={i} className="flex justify-between gap-2 text-slate-300">
                <span className="truncate">{r.label}: {r.location}</span>
                <span className="shrink-0 text-slate-500">{r.km} km · {when(r.time_utc)}</span>
              </div>
            ))}
          </>
        ) : (
          <div className="text-slate-400">{d.roads_error ? <Unavailable err={d.roads_error} /> : 'None reported.'}</div>
        )}
      </div>
      {tides.length > 0 && (
        <div>
          <div className="text-[10px] text-slate-500 mb-0.5">Coast: nearest tide station (NOAA)</div>
          {tides.slice(0, 1).map((t) => {
            const mx = t.max_high_48h;
            const thr = t.thresholds_ft_mllw || {};
            return (
              <div key={t.name} className="text-slate-300">
                <a href={t.url} target="_blank" rel="noopener noreferrer" className="text-slate-200 underline decoration-slate-600">{t.name}</a>{' '}
                ({t.km} km): now {ft(t.observed_ft)}
                {t.surge_ft != null ? `, surge ${t.surge_ft >= 0 ? '+' : ''}${t.surge_ft.toFixed(1)} ft` : ''}.
                {mx ? ` Highest tide next 48 h ≈ ${ft(mx.with_surge_ft)} at ${when(mx.time)}` : ''}
                {thr.minor != null ? `; minor flooding at ${ft(thr.minor)}` : ''}.{' '}
                <b style={{ color: CAT[t.worst_category]?.color }}>
                  {t.worst_category === 'no_flooding' ? 'Below flood level' : t.worst_category === 'unknown' ? 'No flood level published' : `${t.worst_category} coastal flooding possible`}
                </b>
              </div>
            );
          })}
        </div>
      )}

      <div>
        <div className="text-[10px] text-slate-500 mb-0.5">Caltrans within {2 * d.radius_km} km: closures and chain controls</div>
        {ct.length ? (
          ct.slice(0, 4).map((c, i) => (
            <div key={i} className="flex justify-between gap-2 text-slate-300">
              <span className="truncate">{c.label} · {c.route} {c.from}{c.n > 1 ? ` (${c.n} segments)` : ''}</span>
              <span className="shrink-0 text-slate-500">{c.km} km</span>
            </div>
          ))
        ) : (
          <div className="text-slate-400">{d.caltrans_error ? <Unavailable err={d.caltrans_error} /> : 'None in effect.'}</div>
        )}
      </div>
      <div className="text-[9px] text-slate-500 leading-snug">
        CHP and Caltrans cover state highways, and gauges sit on rivers and the coast: streets can flood where nothing shows. A FEMA
        zone is where big floods are expected, not where water is now. Sources: NOAA MRMS, NWS, CHP, Caltrans, NOAA CO-OPS, FEMA,
        USGS.
      </div>
    </div>
  );
}
