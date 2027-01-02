'use client';

import LocalDataAtPoint from './LocalDataAtPoint';
import StormAtPoint from './StormAtPoint';
import React, { useState } from 'react';
import { localTime } from '../lib/time';
import { Home, Flame, CloudRain, X, Wind, Shield, TreePine, History, Droplet, Mountain, Loader2, AlertTriangle, Layers } from 'lucide-react';

interface CorridorMetricsCardProps {
  data: any;
  onClose: () => void;
  storm?: boolean;
  showPartner?: boolean; // the partner (Bellwether) row only while that layer is on
  // Fire-spread simulation through the AI assistant (needs a ForgeNGI sign-in); absent when the assistant is off
  fireSim?: { run: (hours: number) => void; busy: boolean; message: string | null };
  besideAssistant?: boolean; // desktop: the assistant panel is open on the right, so sit to its left
}

const pct = (v: number | null | undefined, d = 3) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(d)}%`);

function Row({ icon, title, children, source }: { icon: React.ReactNode; title: string; children: React.ReactNode; source?: string }) {
  return (
    <div className="p-2.5 rounded-xl bg-slate-900/50 border border-slate-800">
      <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-400 mb-1">{icon} {title}</div>
      <div className="text-xs text-slate-200">{children}</div>
      {source && <div className="text-[10px] text-slate-500 mt-1">{source}</div>}
    </div>
  );
}

export default function CorridorMetricsCard({ data, onClose, storm = false, showPartner = true, fireSim, besideAssistant = false }: CorridorMetricsCardProps) {
  // Replacement cost is an explicit user assumption (no parcel or assessor data is available).
  const [costPerSqft, setCostPerSqft] = useState<string>('');
  const [simHours, setSimHours] = useState<number>(6);
  if (!data) return null;
  const { center } = data;
  const err = (k: string) => data.errors?.[k];
  const w = data.live_weather;
  const bw = data.bellwether;
  const b = data.buildings_in_radius;
  const st = data.nearest_fuel_station;
  const slope = data.terrain_slope_share_pct;
  const sqft = b ? b.footprint_area_m2 * 10.7639 : 0;
  const cost = parseFloat(costPerSqft);

  return (
    <div className={`absolute left-2 right-2 bottom-[76px] max-h-[58vh] md:left-auto md:bottom-auto ${besideAssistant ? 'md:top-[168px] md:right-[452px] md:max-h-[calc(100vh-192px)]' : 'md:top-5 md:right-5 md:max-h-[88vh]'} md:w-[430px] overflow-y-auto glass-panel rounded-2xl p-5 shadow-2xl z-30 border border-slate-700/80 space-y-2.5`}>
      <div className="flex items-center justify-between pb-2 border-b border-slate-800">
        <div className="flex items-center gap-2">
          {storm
            ? <div className="p-2 rounded-lg bg-sky-500/20 text-sky-400 border border-sky-500/30"><CloudRain className="w-5 h-5" /></div>
            : <div className="p-2 rounded-lg bg-orange-500/20 text-orange-400 border border-orange-500/30"><Flame className="w-5 h-5" /></div>}
          <div>
            <h3 className="font-bold text-sm text-slate-100">Location summary</h3>
            <p className="text-xs text-slate-400 font-mono">
              {center.lat.toFixed(5)}, {center.lng.toFixed(5)}{' '}
              <a
                id="open-street-view"
                href={`https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${center.lat.toFixed(5)},${center.lng.toFixed(5)}`}
                target="_blank"
                rel="noopener noreferrer"
                className="font-sans text-sky-300 hover:text-sky-200 underline"
              >
                Street View
              </a>
            </p>
          </div>
        </div>
        <button onClick={onClose} className="p-1.5 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-800"><X className="w-4 h-4" /></button>
      </div>

      {fireSim && !storm && (
        <div id="fire-sim-row" className="p-2.5 rounded-xl bg-orange-500/10 border border-orange-500/30 space-y-1.5">
          <div className="flex items-center gap-2 flex-wrap">
            <button
              id="fire-sim-run"
              onClick={() => fireSim.run(simHours)}
              disabled={fireSim.busy}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-orange-600 hover:bg-orange-500 disabled:opacity-60 text-white text-xs font-bold cursor-pointer disabled:cursor-wait"
            >
              {fireSim.busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Flame className="w-3.5 h-3.5" />}
              {fireSim.busy ? 'Simulating…' : 'Simulate a fire from here'}
            </button>
            <label className="text-[11px] text-slate-300 flex items-center gap-1">
              for
              <select
                id="fire-sim-hours"
                value={simHours}
                onChange={(e) => setSimHours(Number(e.target.value))}
                disabled={fireSim.busy}
                className="bg-slate-900 border border-slate-700 rounded px-1 py-0.5 text-slate-100"
              >
                {[1, 3, 6, 12].map((h) => <option key={h} value={h}>{h} h</option>)}
              </select>
            </label>
          </div>
          <div className="text-[10px] text-slate-400">Planning scenario, not a forecast. Needs a ForgeNGI sign-in in the AI assistant.</div>
          {fireSim.message && <div id="fire-sim-message" className="text-[11px] text-amber-200">{fireSim.message}</div>}
        </div>
      )}

      {/* Storm hazards load on their own, without waiting for the slower location query */}
      <StormAtPoint key={`storm-${center.lat},${center.lng}`} lat={center.lat} lng={center.lng} />
      {data.loading && (
        <div className="flex items-center gap-2 text-xs text-slate-400 py-6 justify-center"><Loader2 className="w-4 h-4 animate-spin" /> Querying live sources…</div>
      )}
      {data.error && <div className="text-xs text-rose-400 flex items-center gap-1.5"><AlertTriangle className="w-4 h-4" /> {data.error}</div>}

      {!data.loading && !data.error && (
        <>
          <Row icon={<Wind className="w-3.5 h-3.5 text-blue-400" />} title="Weather now" source={w ? `${w.model_run_utc ? `NOAA HRRR 3 km, run of ${localTime(w.model_run_utc)}, from NOAA open data` : w.source}, valid ${localTime(w.valid_time_utc)}` : err('live_weather')}>
            {w ? (
              <>
                {w.temperature_f}°F · RH {w.relative_humidity_pct}% · wind {w.wind_direction_cardinal} {w.wind_speed_mph} mph (gust {w.wind_gust_mph})
                {w.alerts?.length ? (
                  <div className="mt-1 text-rose-300 font-semibold">{w.alerts.map((a: any) => a.event).join(' · ')}</div>
                ) : (
                  <div className="mt-0.5 text-[11px] text-slate-500">No active NWS alerts here.</div>
                )}
              </>
            ) : 'Unavailable'}
          </Row>

          <div className={`grid gap-2 ${showPartner ? 'grid-cols-2' : 'grid-cols-1'}`}>
            {showPartner && <Row icon={<Layers className="w-3.5 h-3.5 text-orange-400" />} title="Bellwether" source="Partner GeoTIFF, 2026-04 release">
              {bw ? (
                <>
                  1-yr <b>{pct(bw.prob_1yr)}</b> · 5-yr <b>{pct(bw.prob_5yr, 2)}</b>
                  <div className="text-[11px] text-orange-300">{bw.category_1yr}</div>
                </>
              ) : (
                <span className="text-slate-500">No value here (outside the shared raster or masked)</span>
              )}
            </Row>}
            <Row icon={<Shield className="w-3.5 h-3.5 text-red-400" />} title="CAL FIRE FHSZ" source={data.fhsz?.responsibility_area ? `CAL FIRE, ${data.fhsz.responsibility_area}` : 'CAL FIRE SRA 2023 / LRA 2025'}>
              {data.fhsz ? <b>{data.fhsz.zone}</b> : <span className="text-slate-500">{err('fhsz') || 'Unavailable'}</span>}
            </Row>
          </div>

          <Row icon={<Flame className="w-3.5 h-3.5 text-blue-400" />} title="USDA annual burn probability" source={data.usda_burn_probability ? 'USDA Forest Service, Wildfire Risk to Communities (2024 release; landscape as of 2020)' : err('usda_burn_probability') || 'USDA Wildfire Risk to Communities'}>
            {data.usda_burn_probability ? (
              <>
                <b>{data.usda_burn_probability.pct_per_year.toFixed(2)}%</b> per year
                {data.usda_burn_probability.one_in_n_years ? <span className="text-slate-400"> (about 1 in {data.usda_burn_probability.one_in_n_years.toLocaleString()} years)</span> : null}
              </>
            ) : (
              <span className="text-slate-500">No value here (water or outside coverage)</span>
            )}
          </Row>

          <Row icon={<TreePine className="w-3.5 h-3.5 text-emerald-400" />} title={`Land cover within ${Math.round(data.land_cover?.radius_m || data.radius_meters)} m`} source={data.land_cover?.source || err('land_cover')}>
            {data.land_cover ? (
              <>
                At point: <b>{data.land_cover.at_point}</b>
                <div className="text-[11px] text-slate-400">
                  {Object.entries(data.land_cover.within_radius_pct).map(([k, v]) => `${k} ${v}%`).join(' · ')}
                </div>
              </>
            ) : 'Unavailable'}
          </Row>

          <div className="grid grid-cols-2 gap-2">
            <Row icon={<Home className="w-3.5 h-3.5 text-emerald-400" />} title={`Buildings within ${data.radius_feet} ft`} source="Microsoft US Building Footprints">
              {b ? (
                <>
                  <b>{b.count}</b> footprints · {Math.round(sqft).toLocaleString()} sq ft
                  <div className="text-[11px] text-slate-400">nearest {b.nearest_m?.toFixed(0)} m</div>
                </>
              ) : 'Unavailable'}
            </Row>
            <Row icon={<Mountain className="w-3.5 h-3.5 text-indigo-400" />} title="Slope within ~200 m" source={slope?.source || 'USGS 3DEP DEM'}>
              {slope ? (
                <>
                  ≥30%: <b>{((slope['30_50'] || 0) + (slope.ge50 || 0)).toFixed(0)}%</b> of area
                  <div className="text-[11px] text-slate-400">&lt;15%: {slope.lt15}% · 15–30%: {slope['15_30']}%</div>
                </>
              ) : 'Unavailable'}
            </Row>
          </div>

          <Row icon={<Droplet className="w-3.5 h-3.5 text-teal-400" />} title="Nearest RAWS fuel moisture" source={st ? `${st.source}; ${st.fuel_moisture_10h_pct_time_pst} PST` : err('nearest_fuel_station')}>
            {st ? (
              <>
                <b>{st.fuel_moisture_10h_pct}%</b> 10-h ({st.dryness_class}) at {st.station_name}, {st.distance_km} km away
              </>
            ) : 'No reporting station nearby'}
          </Row>

          <Row icon={<History className="w-3.5 h-3.5 text-amber-400" />} title="Past fires covering this point (1950+)" source="CAL FIRE FRAP perimeters">
            {data.historic_fires?.length
              ? data.historic_fires.map((f: any) => `${f.name} ${f.year} (${Math.round(f.acres).toLocaleString()} ac)`).join(' · ')
              : data.historic_fires ? 'None recorded' : 'Unavailable'}
          </Row>

          {b && (
            <div className="p-2.5 rounded-xl bg-slate-950/50 border border-slate-800 text-xs space-y-1">
              <div className="text-[11px] font-semibold text-slate-400">Replacement-cost estimate (your assumption)</div>
              <div className="flex items-center gap-2">
                <span className="text-slate-400">$/sq ft</span>
                <input
                  value={costPerSqft}
                  onChange={(e) => setCostPerSqft(e.target.value)}
                  placeholder="enter"
                  className="w-20 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-slate-100"
                />
                <span className="text-slate-200">{Number.isFinite(cost) && cost > 0 ? `≈ $${Math.round(sqft * cost).toLocaleString()} for footprint area` : ''}</span>
              </div>
              <div className="text-[10px] text-slate-500">Footprint area × your cost; no parcel, assessor or insurance data are used.</div>
            </div>
          )}
          {data.corridor_note && <div className="text-[10px] text-slate-500">Orange circle: {data.corridor_note}</div>}
          <LocalDataAtPoint key={`${center.lat},${center.lng}`} lat={center.lat} lng={center.lng} />
        </>
      )}
    </div>
  );
}
