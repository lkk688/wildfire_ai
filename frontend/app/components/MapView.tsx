'use client';

import React, { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import { API_BASE, REGIONS, LayerState, getJSON } from '../lib/api';
import { MODULES } from '../lib/modules';
import { WindParticles, ScalarField } from '../lib/windParticles';
import { swrJSON, CacheMeta } from '../lib/cache';
import { WeatherStore } from '../lib/weatherStore';
import type { WxVar } from '../lib/weatherVars';
import { hourColor, fmtHa, ignitionOf, type FireSim } from './FireSimPanel';
import type { FeatureCollection } from 'geojson';

export type LayerToggles = {
  perimeters: boolean;
  hotspots: boolean;
  fuel: boolean;
  slope: boolean;
  buildings: boolean;
  ndvi: boolean;
  fhsz: boolean;
  wrc: boolean;
  wind: boolean;
  alerts: boolean;
  rain: boolean; // observed rainfall, NOAA MRMS
  gauges: boolean; // river and tide gauges with flood status, NWS NWPS
  roads: boolean; // CHP storm-related road incidents
  caltrans: boolean; // Caltrans storm closures and chain controls
  tides: boolean; // NOAA CO-OPS tide stations: surge and coming high tides vs flood levels
  femaZones: boolean; // FEMA NFHL flood zones (zoom 9+)
  debris: boolean; // USGS post-fire debris-flow hazard basins + past-hour rain
};

export type RainHours = 1 | 6 | 24 | 72;
// Programmatic map moves from outside the map: fly to a view, or fly and run the point query there (address search).
export type MapCommand = { kind: 'fly' | 'query'; lat: number; lng: number; zoom?: number; t: number };

interface MapViewProps {
  initialView?: { lat: number; lng: number; zoom: number } | null;
  activeLayer: '1yr' | '5yr' | 'none';
  selectedRegion: string;
  layers: LayerToggles;
  opacity: number;
  onSelectLocation: (data: any) => void;
  onLayerStatsUpdate: (stats: any) => void;
  onLayerStatus: (id: string, s: LayerState) => void;
  wxStore: WeatherStore;
  wxHour: number | null; // epoch hour picked on the time slider; null = now
  wxField: WxVar | 'none';
  geoLayers: string[]; // California data-cache layers drawn as tiles (backend/geodata)
  geoOpacity: number;
  onZoomChange: (z: number) => void;
  rainHours: RainHours;
  command?: MapCommand | null;
  onViewChange?: (v: { lat: number; lng: number; zoom: number }) => void; // after the map stops moving
  fireSim?: FireSim | null; // a simulated fire to draw (isochrones per hour)
  rightInset?: number; // px covered by panels on the right (location card, assistant); fitting a fire keeps clear of it
}

const BUILDING_MIN_ZOOM = 15;
const MIN = 60 * 1000;
const DAY = 24 * 60 * MIN;

// Text from external feeds goes into tooltips: escape it.
const esc = (v: any) =>
  String(v ?? '—').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c] as string));
// long NWS zone lists would cover half the map in a tooltip
const clip = (t: string, n: number) => (t.length > n ? `${t.slice(0, n).replace(/[;,]?\s+\S*$/, '')}; …` : t);
const fmt = (v: any, d = 0) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toLocaleString(undefined, { maximumFractionDigits: d }));
const bboxParam = (b: [number, number, number, number]) => b.map((v) => v.toFixed(5)).join(',');
const when = (v: string | null | undefined) =>
  v ? new Date(v).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) : '—';

export default function MapView({
  initialView,
  activeLayer,
  selectedRegion,
  layers,
  opacity,
  onSelectLocation,
  onLayerStatsUpdate,
  onLayerStatus,
  wxStore,
  wxHour,
  wxField,
  geoLayers,
  geoOpacity,
  onZoomChange,
  rainHours,
  command,
  onViewChange,
  fireSim,
  rightInset = 0,
}: MapViewProps) {
  const [map, setMap] = useState<L.Map | null>(null);
  const refs = useRef<Record<string, L.Layer | null>>({});
  const clickRefs = useRef<{ marker: L.Marker | null; circle: L.Circle | null }>({ marker: null, circle: null });
  const statusRef = useRef(onLayerStatus);
  statusRef.current = onLayerStatus;
  const region = REGIONS[selectedRegion] || REGIONS.san_bruno;

  const setLayer = (id: string, layer: L.Layer | null) => {
    if (!map) return;
    const old = refs.current[id];
    if (old) map.removeLayer(old);
    refs.current[id] = layer;
    if (layer) layer.addTo(map);
  };
  // Cached copies are shown at once and refreshed in the background (lib/cache.ts); the status line says so.
  const meta = useRef<Record<string, CacheMeta>>({});
  const status = (id: string, s: LayerState) => {
    const m = meta.current[id];
    if (m?.cached && s.state === 'ok' && s.detail)
      s = { ...s, detail: `${s.detail} · cached copy from ${new Date(m.fetchedAt).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}` };
    statusRef.current(id, s);
  };
  const fail = (id: string) => (e: Error, hadCopy: boolean, at: number | null) =>
    status(id, hadCopy
      ? { state: 'info', detail: `Source not answering (${String(e.message || e).slice(0, 120)}); showing the copy from ${at ? new Date(at).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) : 'earlier'}` }
      : { state: 'error', detail: String(e.message || e) });

  // Map init
  useEffect(() => {
    const m = L.map('leaflet-map', {
      center: initialView ? [initialView.lat, initialView.lng] : region.center,
      zoom: initialView ? initialView.zoom : 13,
      zoomControl: false,
    });
    // Keyless Esri basemaps (the CARTO tiles used before now require an API key)
    const esri = (svc: string) => `https://server.arcgisonline.com/ArcGIS/rest/services/${svc}/MapServer/tile/{z}/{y}/{x}`;
    const data =
      (MODULES.partner ? 'Bellwether (X), ' : '') + 'NIFC, CAL FIRE, NASA FIRMS, CDEC, NOAA HRRR & NBM (NOAA Open Data on AWS), NOAA NWS, USGS 3DEP, USDA Forest Service WRC, Copernicus Sentinel-2/Esri, ESA WorldCover, Microsoft Building Footprints';
    const dark = L.layerGroup([
      L.tileLayer(esri('Canvas/World_Dark_Gray_Base'), { maxZoom: 19, maxNativeZoom: 16, attribution: `Esri, HERE, Garmin, OSM | ${data}` }),
      L.tileLayer(esri('Canvas/World_Dark_Gray_Reference'), { maxZoom: 19, maxNativeZoom: 16 }),
    ]);
    const imagery = L.tileLayer(esri('World_Imagery'), { maxZoom: 19, attribution: `Esri, Maxar, Earthstar Geographics | ${data}` });
    const topo = L.tileLayer(esri('World_Topo_Map'), { maxZoom: 19, attribution: `Esri, USGS, NOAA | ${data}` });
    dark.addTo(m);
    if (!initialView) {
      const [w, so, e, n] = region.bbox;
      m.fitBounds([[so, w], [n, e]], { padding: [20, 20] }); // whole region box in view
    }
    L.control.layers({ 'Dark gray': dark, 'Satellite imagery': imagery, Topographic: topo }, {}, { position: 'topleft' }).addTo(m);
    L.control.zoom({ position: 'bottomleft' }).addTo(m);
    L.control.scale({ position: 'bottomleft', imperial: true }).addTo(m);
    setMap(m);
    return () => {
      m.remove();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const firstRegion = useRef(true);
  useEffect(() => {
    if (!map) return;
    if (firstRegion.current && initialView) {
      firstRegion.current = false; // keep the URL's view on first load
      return;
    }
    firstRegion.current = false;
    const [w, so, e, n] = region.bbox;
    map.flyToBounds([[so, w], [n, e]], { padding: [20, 20], duration: 1.2 });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, selectedRegion]);

  // ---------------------------------------------------------------- Bellwether (partner GeoTIFF)
  useEffect(() => {
    if (!map) return;
    setLayer('bellwether', null);
    if (activeLayer === 'none') {
      status('bellwether', { state: 'off' });
      return;
    }
    status('bellwether', { state: 'loading' });
    return swrJSON(`/api/layers/bellwether?is_5_year=${activeLayer === '5yr'}&region=${selectedRegion}`, DAY, (d, m) => {
      meta.current['bellwether'] = m;
        const lyr = d.layer;
        if (!lyr?.covered) {
          onLayerStatsUpdate(null);
          status('bellwether', { state: 'info', detail: lyr?.reason || 'No coverage here' });
          return;
        }
        setLayer('bellwether', L.imageOverlay(`${API_BASE}${lyr.image_url}`, lyr.bounds, { opacity, interactive: false }));
        onLayerStatsUpdate(lyr.stats);
        status('bellwether', {
          state: 'ok',
          detail: `${lyr.window}; values for ${fmt(lyr.valid_share_pct, 1)}% of this region`,
        });
    }, fail('bellwether'));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, activeLayer, selectedRegion]);

  useEffect(() => {
    const o = refs.current.bellwether as L.ImageOverlay | null;
    if (o) o.setOpacity(opacity);
  }, [opacity]);

  // ---------------------------------------------------------------- Fire perimeters and incidents
  useEffect(() => {
    if (!map) return;
    setLayer('perimeters', null);
    if (!layers.perimeters) return status('perimeters', { state: 'off' });
    status('perimeters', { state: 'loading' });
    return swrJSON(`/api/layers/perimeters?bbox=${bboxParam(region.bbox)}`, 5 * MIN, (d, m) => {
      meta.current['perimeters'] = m;
        const group = L.layerGroup();
        L.geoJSON(d.historic, {
          style: () => ({ color: '#f59e0b', weight: 1.2, dashArray: '4 4', fillColor: '#f59e0b', fillOpacity: 0.08 }),
          onEachFeature: (f, l) => {
            const p = f.properties;
            l.bindTooltip(
              `<div class="text-xs"><b>${esc(p.name)} (${esc(p.year)})</b><br/>${fmt(p.acres)} acres<br/><span class="opacity-70">${esc(p.source)}</span></div>`,
              { sticky: true },
            );
          },
        }).addTo(group);
        L.geoJSON(d.current, {
          style: () => ({ color: '#ef4444', weight: 2.5, fillColor: '#ef4444', fillOpacity: 0.3 }),
          onEachFeature: (f, l) => {
            const p = f.properties;
            l.bindTooltip(
              `<div class="text-xs"><b>${esc(p.name)}</b><br/>${fmt(p.acres)} acres · contained ${p.percent_contained ?? '—'}%<br/>Discovered ${esc(p.discovered)}<br/>Perimeter updated ${esc(p.perimeter_updated)}<br/><span class="opacity-70">${esc(p.source)}</span></div>`,
              { sticky: true },
            );
          },
        }).addTo(group);
        L.geoJSON(d.incidents, {
          pointToLayer: (_f, ll) =>
            L.circleMarker(ll, { radius: 7, color: '#fff', weight: 1.5, fillColor: '#dc2626', fillOpacity: 0.95 }),
          onEachFeature: (f, l) => {
            const p = f.properties;
            l.bindTooltip(
              `<div class="text-xs"><b>${esc(p.name)}</b> (${esc(p.county)})<br/>${fmt(p.acres)} acres · ${p.percent_contained ?? '—'}% contained<br/>Updated ${esc(p.updated)}<br/><span class="opacity-70">${esc(p.source)}</span></div>`,
            );
          },
        }).addTo(group);
        setLayer('perimeters', group);
        const err = Object.keys(d.errors || {}).length ? ` (failed: ${Object.keys(d.errors).join(', ')})` : '';
        status('perimeters', {
          state: err ? 'error' : 'ok',
          detail: `${d.current.features.length} current perimeters and ${d.incidents.features.length} CAL FIRE incidents statewide; ${d.historic.features.length} past fires (1950+) in this region${err}`,
        });
    }, fail('perimeters'));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.perimeters, selectedRegion]);

  // ---------------------------------------------------------------- NASA FIRMS hotspots (California, 24 h)
  useEffect(() => {
    if (!map) return;
    setLayer('hotspots', null);
    if (!layers.hotspots) return status('hotspots', { state: 'off' });
    status('hotspots', { state: 'loading' });
    return swrJSON('/api/layers/firms-hotspots', 10 * MIN, (d, m) => {
      meta.current['hotspots'] = m;
        const fc = d.hotspots;
        setLayer(
          'hotspots',
          L.geoJSON(fc, {
            pointToLayer: (f, ll) =>
              L.circleMarker(ll, {
                radius: Math.min(4 + Math.sqrt(f.properties.frp_mw || 0), 12),
                color: '#7c2d12',
                weight: 1,
                fillColor: (f.properties.frp_mw || 0) > 20 ? '#f97316' : '#fbbf24',
                fillOpacity: 0.85,
              }),
            onEachFeature: (f, l) => {
              const p = f.properties;
              l.bindTooltip(
                `<div class="text-xs"><b>${esc(p.sensor)} detection</b><br/>${esc(p.acquired_utc)} (${p.day_night === 'D' ? 'day' : 'night'})<br/>FRP ${fmt(p.frp_mw, 1)} MW · I4 ${fmt(p.brightness_ti4_k, 1)} K · confidence ${esc(p.confidence)}<br/><span class="opacity-70">${esc(p.source)}</span></div>`,
              );
            },
          }),
        );
        status('hotspots', {
          state: 'ok',
          detail: `${fc.features.length} VIIRS detections in California, last 24 h${fc.errors?.length ? ` (missing: ${fc.errors.length} sensor file)` : ''}`,
        });
    }, fail('hotspots'));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.hotspots]);

  // ---------------------------------------------------------------- CDEC RAWS fuel moisture
  useEffect(() => {
    if (!map) return;
    setLayer('fuel', null);
    if (!layers.fuel) return status('fuel', { state: 'off' });
    status('fuel', { state: 'loading' });
    return swrJSON(`/api/layers/fuel-moisture?bbox=${bboxParam(region.bbox)}`, 15 * MIN, (d, m) => {
      meta.current['fuel'] = m;
        const fc = d.stations;
        const color = (fm: number | null) =>
          fm === null || fm === undefined ? '#64748b' : fm <= 6 ? '#dc2626' : fm <= 10 ? '#f97316' : fm <= 15 ? '#eab308' : '#14b8a6';
        setLayer(
          'fuel',
          L.geoJSON(fc, {
            pointToLayer: (f, ll) =>
              L.circleMarker(ll, { radius: 9, color: '#0f172a', weight: 2, fillColor: color(f.properties.fuel_moisture_10h_pct), fillOpacity: 0.95 }),
            onEachFeature: (f, l) => {
              const p = f.properties;
              l.bindTooltip(
                `<div class="text-xs"><b>RAWS ${esc(p.station_name)} (${esc(p.station_id)})</b><br/>10-h fuel moisture: <b>${p.fuel_moisture_10h_pct ?? '—'}%</b> (${esc(p.dryness_class)})<br/>${p.air_temp_f ?? '—'}°F · RH ${p.rel_humidity_pct ?? '—'}% · wind ${p.wind_speed_mph ?? '—'} mph${p.wind_gust_mph != null ? ` (gust ${p.wind_gust_mph})` : ''}<br/>Observed ${esc(p.fuel_moisture_10h_pct_time_pst)} PST · ${esc(p.operator)}<br/><span class="opacity-70">${esc(p.source)}</span></div>`,
              );
            },
          }),
        );
        const withData = fc.features.filter((f: any) => f.properties.fuel_moisture_10h_pct != null).length;
        status('fuel', { state: 'ok', detail: `${withData}/${fc.features.length} stations reporting (hourly, PST)` });
    }, fail('fuel'));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.fuel, selectedRegion]);

  // ---------------------------------------------------------------- Raster overlays: slope, USDA burn probability, NDVI
  const rasterLayer = (id: string, on: boolean, path: string, op: number, detail: (l: any) => string, ttl = 7 * DAY) => {
    if (!map) return;
    setLayer(id, null);
    if (!on) return status(id, { state: 'off' });
    status(id, { state: 'loading' });
    return swrJSON(path, ttl, (d, m) => {
      meta.current[id] = m;
        setLayer(id, L.imageOverlay(`${API_BASE}${d.layer.image_url}`, d.layer.bounds, { opacity: op, interactive: false }));
        status(id, { state: 'ok', detail: detail(d.layer) });
    }, fail(id));
  };
  useEffect(() => {
    return rasterLayer('slope', layers.slope, `/api/layers/terrain-slope?bbox=${bboxParam(region.bbox)}`, 0.75, (l) =>
      `~${l.pixel_m} m pixels; ≥30% slope on ${fmt((l.area_share_pct['30_50'] || 0) + (l.area_share_pct.ge50 || 0), 1)}% of the region`,
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.slope, selectedRegion]);
  useEffect(() => {
    return rasterLayer('wrc', layers.wrc, `/api/layers/wrc-burn-probability?bbox=${bboxParam(region.bbox)}`, 0.8, (l) =>
      `30 m; max ${fmt(l.max_annual_bp * 100, 2)}%/yr, median ${fmt((l.median_annual_bp_nonzero ?? 0) * 100, 2)}%/yr (landscape as of 2020)`,
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.wrc, selectedRegion]);
  useEffect(() => {
    return rasterLayer('ndvi', layers.ndvi, `/api/layers/ndvi?bbox=${bboxParam(region.bbox)}`, 0.7, (l) =>
      `Scene ${l.acquired_utc?.slice(0, 10)} (${l.cloud_cover_pct}% cloud)`, DAY,
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.ndvi, selectedRegion]);

  // ---------------------------------------------------------------- CAL FIRE FHSZ
  useEffect(() => {
    if (!map) return;
    setLayer('fhsz', null);
    if (!layers.fhsz) return status('fhsz', { state: 'off' });
    status('fhsz', { state: 'loading' });
    return swrJSON(`/api/layers/fhsz?bbox=${bboxParam(region.bbox)}`, DAY, (d, m) => {
      meta.current['fhsz'] = m;
        setLayer(
          'fhsz',
          L.geoJSON(d.zones, {
            style: (f) => ({ color: f?.properties?.color, weight: 1, fillColor: f?.properties?.color, fillOpacity: 0.18 }),
            onEachFeature: (f, l) =>
              l.bindTooltip(`<div class="text-xs"><b>FHSZ ${esc(f.properties.zone)}</b><br/>${esc(f.properties.source)}</div>`, { sticky: true }),
          }),
        );
        status('fhsz', { state: 'ok', detail: `${d.zones.features.length} zone polygons (SRA 2023, LRA 2025)` });
    }, fail('fhsz'));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.fhsz, selectedRegion]);

  // ---------------------------------------------------------------- NOAA HRRR + NBM weather (time slider)
  const wxOn = layers.wind || wxField !== 'none';
  const hourNow = () => Math.floor(Date.now() / 3600000);
  const hourRef = useRef<number>(wxHour ?? hourNow());
  hourRef.current = wxHour ?? hourNow();

  // load the tiles that cover the view, now and after every move
  useEffect(() => {
    if (!map || !wxOn) return;
    const load = () => {
      const b = map.getBounds().pad(0.1);
      wxStore.setView(b.getWest(), b.getSouth(), b.getEast(), b.getNorth());
    };
    load();
    map.on('moveend', load);
    const refresh = setInterval(load, 10 * MIN);
    return () => {
      map.off('moveend', load);
      clearInterval(refresh);
    };
  }, [map, wxOn, wxStore]);

  // status lines for the weather layers, from the tile store
  useEffect(() => {
    const upd = () => {
      const st = wxStore.status();
      const base = `NOAA HRRR (hourly, 48 h) then NBM (to ~10 days); ${st.tiles} tile${st.tiles === 1 ? '' : 's'} at ${st.step}° spacing${st.fromCache ? `, ${st.fromCache} from cache` : ''}`;
      const s: LayerState = st.loading && !st.tiles
        ? { state: 'loading' }
        : st.failed && !st.tiles
          ? { state: 'error', detail: `Weather not available (${st.error}); retrying every minute` }
          : st.failed
            ? { state: 'info', detail: `${base}. ${st.failed} tile${st.failed > 1 ? 's' : ''} did not load (${st.error}); retrying` }
            : { state: 'ok', detail: `${base}. Pick the hour on the time slider; hover the map for values.` };
      if (layers.wind) status('wind', s);
      if (wxField !== 'none') status('wxfield', s);
    };
    if (!layers.wind) status('wind', { state: 'off' });
    if (wxField === 'none') status('wxfield', { state: 'off' });
    if (!wxOn) return;
    upd();
    return wxStore.subscribe(upd);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wxStore, layers.wind, wxField, wxOn]);

  // animated wind
  const windRef = useRef<WindParticles | null>(null);
  useEffect(() => {
    if (!map || !layers.wind) return;
    const layer = new WindParticles(wxStore, hourRef.current);
    windRef.current = layer;
    layer.addTo(map);
    return () => {
      windRef.current = null;
      map.removeLayer(layer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.wind, wxStore]);

  // colour field (temperature, humidity, gusts, rain, cloud, fire weather)
  const fieldRef = useRef<ScalarField | null>(null);
  useEffect(() => {
    if (!map || wxField === 'none') return;
    const layer = new ScalarField(wxStore, wxField, hourRef.current);
    fieldRef.current = layer;
    layer.addTo(map);
    return () => {
      fieldRef.current = null;
      map.removeLayer(layer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, wxField === 'none', wxStore]);

  useEffect(() => {
    const h = wxHour ?? hourNow();
    windRef.current?.setHour(h);
    if (wxField !== 'none') fieldRef.current?.set(wxField, h);
  }, [wxHour, wxField]);

  // hover position feeds the readout on the time slider
  useEffect(() => {
    if (!map) return;
    const mv = (e: L.LeafletMouseEvent) => wxStore.setHover({ lat: e.latlng.lat, lng: e.latlng.lng });
    const out = () => wxStore.setHover(null);
    map.on('mousemove', mv);
    map.on('mouseout', out);
    return () => {
      map.off('mousemove', mv);
      map.off('mouseout', out);
    };
  }, [map, wxStore]);

  // ---------------------------------------------------------------- NWS watches / warnings / advisories (all of CA)
  // The feed lists alerts that are active or upcoming; the map shows those in effect at the slider's hour.
  const alertsRef = useRef<any>(null);
  const drawAlerts = () => {
    const fc = alertsRef.current;
    if (!map || !fc || !layers.alerts) return;
    const t = (wxHour ?? hourNow()) * 3600000;
    const rank = (p: any) =>
      (/Warning/.test(p.event) ? 30 : /Watch/.test(p.event) ? 20 : /Advisory/.test(p.event) ? 10 : 0) +
      (({ Extreme: 4, Severe: 3, Moderate: 2, Minor: 1 } as Record<string, number>)[p.severity] || 0);
    const live = fc.features
      .filter((f: any) => {
        const on = Date.parse(f.properties.onset || '') || 0, end = Date.parse(f.properties.ends || '') || Infinity;
        return on <= t + 3599999 && t < end;
      })
      .sort((x: any, y: any) => rank(x.properties) - rank(y.properties)); // warnings drawn on top
    const group = L.geoJSON({ type: 'FeatureCollection', features: live } as any, {
        // NWS colours are kept, but only warnings are shaded: watches and advisories often stack several deep over the
        // same zones, and their (often green) fill made whole regions look tinted, like the 'no flooding' green.
        style: (f) => {
          const warn = /Warning/.test(f?.properties?.event || '');
          return { color: f?.properties?.color, weight: warn ? 2 : 1.5, dashArray: warn ? undefined : '6 4', fillColor: f?.properties?.color, fillOpacity: warn ? 0.12 : 0.02 };
        },
        onEachFeature: (f, l) =>
          l.bindTooltip(
            `<div class="text-xs" style="width:300px;white-space:normal"><b>${esc(f.properties.event)}</b> <span style="opacity:.7">(${esc(f.properties.severity)})</span><br/>` +
              `${esc(when(f.properties.onset))} – ${esc(when(f.properties.ends))}<br/>` +
              `<span style="opacity:.8">${esc(clip(f.properties.area || '', 160))}</span><br/><span style="opacity:.7">${esc(f.properties.sender)} · National Weather Service</span></div>`,
            { sticky: true },
          ),
    });
    setLayer('alerts', group);
    alertGroupRef.current = group;
    const n = new Set(live.map((f: any) => f.properties.headline)).size;
    const at = wxHour == null ? 'now' : `at ${new Date(t).toLocaleString([], { weekday: 'short', hour: 'numeric' })}`;
    alertStatusRef.current = {
      state: fc.stale ? 'info' : 'ok',
      detail:
        (fc.stale ? `api.weather.gov is not answering; alerts as of ${new Date(fc.fetched_utc).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}. ` : '') +
        `${n} of ${fc.alert_count} active or upcoming California alerts in effect ${at}. Past alerts that have expired are not in the NWS feed.`,
    };
    alertLegend();
  };
  // The legend lists only the alert types drawn in the current view (warnings first), not every type in the state
  const alertGroupRef = useRef<L.GeoJSON | null>(null);
  const alertStatusRef = useRef<LayerState | null>(null);
  const alertLegend = () => {
    const g = alertGroupRef.current, st = alertStatusRef.current;
    if (!map || !g || !st) return;
    const view = map.getBounds();
    const events = new Map<string, { color: string; rank: number }>();
    g.eachLayer((l: any) => {
      const p = l.feature?.properties;
      if (!p || events.has(p.event) || !l.getBounds?.().intersects(view)) return;
      const rank = /Warning/.test(p.event) ? 0 : /Watch/.test(p.event) ? 1 : /Advisory/.test(p.event) ? 2 : 3;
      events.set(p.event, { color: p.color, rank });
    });
    const sw = [...events].sort((a, b) => a[1].rank - b[1].rank).map(([label, v]) => ({ label, color: v.color }));
    status('alerts', { ...st, swatches: sw.length ? sw : [{ label: 'None in this view', color: '#475569' }] });
  };
  useEffect(() => {
    if (!map) return;
    const h = () => alertLegend();
    map.on('moveend', h);
    return () => {
      map.off('moveend', h);
    };
  }, [map]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!map) return;
    setLayer('alerts', null);
    alertGroupRef.current = null; // stops the view-dependent legend from reviving a switched-off layer
    if (!layers.alerts) return status('alerts', { state: 'off' });
    status('alerts', { state: 'loading' });
    let cancel = () => {};
    const load = () => {
      cancel();
      cancel = swrJSON('/api/weather/alerts?area=CA', 5 * MIN, (d) => {
        alertsRef.current = d.alerts;
        drawAlerts();
      }, fail('alerts'));
    };
    load();
    const refresh = setInterval(load, 5 * MIN);
    return () => {
      cancel();
      clearInterval(refresh);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.alerts]);
  useEffect(() => {
    drawAlerts();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wxHour]);

  // ---------------------------------------------------------------- Storm: observed rainfall (NOAA MRMS, 1 km)
  // Tiles are drawn on the server from the latest MRMS file; the URL carries its valid time so a new hour reloads them.
  useEffect(() => {
    if (!map) return;
    setLayer('rain', null);
    if (!layers.rain) return status('rain', { state: 'off' });
    status('rain', { state: 'loading' });
    let alive = true;
    let stamp = '';
    const load = () =>
      getJSON('/api/storm/rain-info')
        .then((d) => {
          if (!alive) return;
          const p = d.rain.products[`${rainHours}h`];
          if (!p || p.error) throw new Error(p?.error || 'no MRMS rainfall product');
          if (p.valid_utc !== stamp) {
            stamp = p.valid_utc;
            setLayer(
              'rain',
              L.tileLayer(`${API_BASE}/api/storm/rain/${rainHours}/{z}/{x}/{y}.png?v=${encodeURIComponent(stamp)}`, {
                maxZoom: 19,
                maxNativeZoom: 11,
                opacity: 0.65,
                zIndex: 380,
                attribution: 'Rainfall: NOAA MRMS',
              }),
            );
          }
          status('rain', {
            state: 'ok',
            detail:
              `Rain in the ${rainHours} h ending ${when(p.valid_utc)} (radar + rain gauges, about 1 h behind). ` +
              `Largest total in California: ${p.max_in_ca} in. Clear = under 0.01 in or no radar coverage.`,
          });
        })
        .catch((e) => alive && status('rain', { state: 'error', detail: String(e.message || e) }));
    load();
    const t = setInterval(load, 5 * MIN);
    return () => {
      alive = false;
      clearInterval(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.rain, rainHours]);

  // ---------------------------------------------------------------- Storm: river and tide gauges (NWS NWPS)
  // Gauges without NWS flood categories are left out; gauges at or above action stage are drawn larger and on top.
  useEffect(() => {
    if (!map) return;
    setLayer('gauges', null);
    if (!layers.gauges) return status('gauges', { state: 'off' });
    status('gauges', { state: 'loading' });
    let cancel = () => {};
    const load = () => {
      cancel();
      cancel = swrJSON('/api/storm/gauges', 10 * MIN, (d) => {
        const fc = d.gauges;
        const shown = fc.features.filter((f: any) => f.properties.worst_category !== 'unknown');
        const cat = (c: string) => (({ no_flooding: 'no flooding', action: 'action stage (near flood)', minor: 'minor flooding', moderate: 'moderate flooding', major: 'major flooding' } as Record<string, string>)[c] || 'not available');
        setLayer(
          'gauges',
          L.geoJSON({ type: 'FeatureCollection', features: shown } as any, {
            pointToLayer: (f, ll) => {
              const r = f.properties.rank;
              return L.circleMarker(ll, {
                radius: r >= 1 ? 5 + 2 * r : 3,
                color: r >= 1 ? '#0f172a' : '#166534',
                weight: r >= 1 ? 1.5 : 1,
                fillColor: f.properties.color,
                fillOpacity: r >= 1 ? 0.95 : 0.35,
                bubblingMouseEvents: false,
              });
            },
            onEachFeature: (f, l) => {
              const p = f.properties;
              const stage = p.observed_stage != null ? `${fmt(p.observed_stage, 2)} ${esc(p.stage_unit)}` : '—';
              const fcst = p.forecast_stage != null ? `<br/>Forecast: ${fmt(p.forecast_stage, 2)} ${esc(p.stage_unit)}, <b>${esc(cat(p.forecast_category))}</b>${p.forecast_time ? ` (${esc(when(p.forecast_time))})` : ''}` : '';
              const html =
                `<div class="text-xs" style="width:260px;white-space:normal"><b>${esc(p.name)}</b> <span style="opacity:.7">(${esc(p.lid)})</span><br/>` +
                `Now: ${stage}, <b>${esc(cat(p.observed_category))}</b>${p.observed_time ? ` (${esc(when(p.observed_time))})` : ''}${fcst}<br/>` +
                `<span style="opacity:.7">NWS National Water Prediction Service</span></div>`;
              l.bindTooltip(html, { sticky: true });
              l.bindPopup(html.replace('</div>', `<br/><a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">Hydrograph and flood stages at water.noaa.gov</a></div>`));
            },
          }),
        );
        const c = fc.counts || {};
        const flooding = (c.minor || 0) + (c.moderate || 0) + (c.major || 0);
        status('gauges', {
          state: fc.stale ? 'info' : 'ok',
          detail:
            (fc.stale ? `NWPS is not answering; data as of ${when(fc.fetched_utc)}. ` : '') +
            `${shown.length} California gauges with flood stages: ${flooding} in flood now or forecast (major ${c.major || 0}, moderate ${c.moderate || 0}, minor ${c.minor || 0}), ${c.action || 0} at action stage. Click a gauge for its hydrograph.`,
        });
      }, fail('gauges'));
    };
    load();
    const t = setInterval(load, 10 * MIN);
    return () => {
      cancel();
      clearInterval(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.gauges]);

  // ---------------------------------------------------------------- Storm: CHP road incidents (flooding, closures, slides, trees)
  useEffect(() => {
    if (!map) return;
    setLayer('roads', null);
    if (!layers.roads) return status('roads', { state: 'off' });
    status('roads', { state: 'loading' });
    let cancel = () => {};
    const load = () => {
      cancel();
      cancel = swrJSON('/api/storm/road-incidents', 2 * MIN, (d) => {
        const fc = d.roads;
        const order: Record<string, number> = { weather: 0, hazard: 1, tree: 2, slide: 3, closure: 4, flood: 5 };
        const feats = [...fc.features].sort((a: any, b: any) => (order[a.properties.kind] ?? 0) - (order[b.properties.kind] ?? 0));
        setLayer(
          'roads',
          L.geoJSON({ type: 'FeatureCollection', features: feats } as any, {
            pointToLayer: (f, ll) =>
              L.circleMarker(ll, {
                radius: ['flood', 'closure', 'slide'].includes(f.properties.kind) ? 7 : 5,
                color: '#f8fafc',
                weight: 1.5,
                fillColor: f.properties.color,
                fillOpacity: 0.95,
                bubblingMouseEvents: false,
              }),
            onEachFeature: (f, l) => {
              const p = f.properties;
              l.bindTooltip(
                `<div class="text-xs" style="width:260px;white-space:normal"><b>${esc(p.label)}</b><br/>${esc(p.location)}${p.location_desc ? ` <span style="opacity:.7">(${esc(p.location_desc)})</span>` : ''}<br/>` +
                  `${esc(p.area)} · reported ${esc(when(p.time_utc))}<br/><span style="opacity:.7">CHP: ${esc(p.chp_type)}</span></div>`,
                { sticky: true },
              );
            },
          }),
        );
        const c = fc.counts || {};
        status('roads', {
          state: fc.stale ? 'info' : 'ok',
          detail:
            (fc.stale ? `The CHP feed is not answering; incidents as of ${when(fc.fetched_utc)}. ` : '') +
            `${fc.features.length} open CHP incidents: ${c.flood || 0} roadway flooding, ${c.closure || 0} closures, ${c.slide || 0} slides, ${c.tree || 0} trees or wires down. State highways and freeways only; local streets are not covered.`,
        });
      }, fail('roads'));
    };
    load();
    const t = setInterval(load, 2 * MIN);
    return () => {
      cancel();
      clearInterval(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.roads]);

  // ---------------------------------------------------------------- Storm: Caltrans storm closures and chain controls
  useEffect(() => {
    if (!map) return;
    setLayer('caltrans', null);
    if (!layers.caltrans) return status('caltrans', { state: 'off' });
    status('caltrans', { state: 'loading' });
    let cancel = () => {};
    const load = () => {
      cancel();
      cancel = swrJSON('/api/storm/caltrans', 5 * MIN, (d) => {
        const fc = d.caltrans;
        const g = L.layerGroup();
        const rank = (p: any) => (p.type === 'closure' ? (p.kind === 'full' ? 3 : 2) : p.kind === 'RC' || p.kind === 'HT' ? 3 : 1);
        const feats = [...fc.features].sort((a: any, b: any) => rank(a.properties) - rank(b.properties));
        for (const f of feats) {
          const p = f.properties;
          const [lon, lat] = f.geometry.coordinates;
          if (p.type === 'closure' && p.end_lat != null && p.end_lon != null) {
            // Only the two ends are published: a straight line is drawn for short segments; longer ones (which follow
            // winding roads) get a small marker at the far end instead.
            const km = Math.hypot((p.end_lon - lon) * 111.32 * Math.cos((lat * Math.PI) / 180), (p.end_lat - lat) * 110.57);
            if (km <= 15) L.polyline([[lat, lon], [p.end_lat, p.end_lon]], { color: p.color, weight: 5, opacity: 0.85, interactive: false }).addTo(g);
            else if (km > 0.5)
              L.circleMarker([p.end_lat, p.end_lon], { radius: 4, color: '#f8fafc', weight: 1, fillColor: p.color, fillOpacity: 0.9 })
                .bindTooltip(`<div class="text-xs"><b>End of closure</b>: ${esc(p.label)}<br/>${esc(p.route)} ${esc(p.from)} → ${esc(p.to)} (≈${fmt(km)} km)</div>`, { sticky: true })
                .addTo(g);
          }
          const code = p.type === 'chain' ? (p.kind === 'RC' ? 'X' : p.kind.replace('R-', 'R')) : p.kind === 'full' ? '⛔' : '!';
          const m = L.marker([lat, lon], {
            icon: L.divIcon({
              className: '',
              html: `<div style="background:${p.color};color:${p.color === '#f2d22e' ? '#111' : '#fff'};border:1.5px solid #f8fafc;border-radius:${p.type === 'chain' ? '3px' : '50%'};font:700 9px/14px system-ui;min-width:16px;height:16px;padding:0 2px;text-align:center;box-shadow:0 0 2px #000">${esc(code)}</div>`,
              iconSize: [18, 18],
              iconAnchor: [9, 9],
            }),
            bubblingMouseEvents: false,
          } as any);
          const html =
            `<div class="text-xs" style="width:270px;white-space:normal"><b>${esc(p.label)}</b><br/>${esc(p.route)} ${esc(p.direction || '')}<br/>` +
            (p.type === 'closure'
              ? `${esc(p.from)}${p.to && p.to !== p.from ? ` → ${esc(p.to)}` : ''}<br/>${p.lanes_closed ? `${esc(p.lanes_closed)} of ${esc(p.lanes_total)} lanes · ` : ''}` +
                `since ${esc(when(p.start_utc))}${p.end_utc ? `, expected until ${esc(when(p.end_utc))}` : ', no end time given'}${p.confirmed_in_place ? '' : ' (scheduled window)'}`
              : `${esc(p.from)}${p.elevation_ft ? ` · ${esc(p.elevation_ft)} ft` : ''}<br/>In effect since ${esc(when(p.start_utc))}`) +
            `<br/><span style="opacity:.7">Caltrans (${esc(p.county)} County)</span></div>`;
          m.bindTooltip(html, { sticky: true });
          m.addTo(g);
        }
        setLayer('caltrans', g);
        const c = fc.counts || {};
        status('caltrans', {
          state: fc.stale ? 'info' : 'ok',
          detail:
            (fc.stale ? `Caltrans is not answering; data as of ${when(fc.fetched_utc)}. ` : '') +
            `${(c.full || 0) + (c.partial || 0)} storm-related closures in effect (${c.full || 0} full), chain controls: R-1 ${c['R-1'] || 0}, R-2 ${c['R-2'] || 0}, R-3 ${c['R-3'] || 0}, closed ${c.RC || 0}. Check quickmap.dot.ca.gov before driving.`,
        });
      }, fail('caltrans'));
    };
    load();
    const t = setInterval(load, 5 * MIN);
    return () => {
      cancel();
      clearInterval(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.caltrans]);

  // ---------------------------------------------------------------- Storm: coastal water levels (NOAA CO-OPS)
  useEffect(() => {
    if (!map) return;
    setLayer('tides', null);
    if (!layers.tides) return status('tides', { state: 'off' });
    status('tides', { state: 'loading' });
    let cancel = () => {};
    const load = () => {
      cancel();
      cancel = swrJSON('/api/storm/tides', 6 * MIN, (d) => {
        const fc = d.tides;
        const cat = (c: string) => (({ no_flooding: 'below flood level', minor: 'minor coastal flooding', moderate: 'moderate coastal flooding', major: 'major coastal flooding' } as Record<string, string>)[c] || 'no flood level published');
        setLayer(
          'tides',
          L.geoJSON(fc as any, {
            pointToLayer: (f, ll) => {
              const r = f.properties.rank;
              return L.marker(ll, {
                icon: L.divIcon({
                  className: '',
                  html: `<div style="width:${r >= 2 ? 18 : 13}px;height:${r >= 2 ? 18 : 13}px;background:${f.properties.color};border:2px solid #e0f2fe;transform:rotate(45deg);box-shadow:0 0 3px #000"></div>`,
                  iconSize: [18, 18],
                  iconAnchor: [9, 9],
                }),
                bubblingMouseEvents: false,
                zIndexOffset: 100 * r,
              } as any);
            },
            onEachFeature: (f, l) => {
              const p = f.properties;
              const t = p.thresholds_ft_mllw || {};
              const mx = p.max_high_48h;
              const html =
                `<div class="text-xs" style="width:280px;white-space:normal"><b>${esc(p.name)}</b> tide station<br/>` +
                `Now: ${p.observed_ft != null ? `${fmt(p.observed_ft, 2)} ft` : '—'}${p.surge_ft != null ? `, surge ${p.surge_ft >= 0 ? '+' : ''}${fmt(p.surge_ft, 2)} ft above the predicted tide` : ''}${p.observed_time ? ` (${esc(when(p.observed_time))})` : ''}<br/>` +
                (mx ? `Highest tide in the next 48 h: ${fmt(mx.tide_ft, 2)} ft at ${esc(when(mx.time))}${p.surge_ft > 0 ? `, about <b>${fmt(mx.with_surge_ft, 2)} ft</b> with today's surge` : ''}<br/>` : '') +
                (t.minor != null ? `Flood levels: minor ${fmt(t.minor, 2)}, moderate ${fmt(t.moderate, 2)}${t.major != null ? `, major ${fmt(t.major, 2)}` : ''} ft<br/>` : '') +
                `<b>${esc(cat(p.worst_category))}</b>${p.margin_to_minor_ft != null && p.worst_category === 'no_flooding' ? ` (${fmt(p.margin_to_minor_ft, 2)} ft below minor)` : ''}<br/>` +
                `<span style="opacity:.7">Feet above mean lower low water · NOAA Tides &amp; Currents</span></div>`;
              l.bindTooltip(html, { sticky: true });
              l.bindPopup(html.replace('</div>', `<br/><a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">Water level chart at tidesandcurrents.noaa.gov</a></div>`));
            },
          }),
        );
        const flood = fc.features.filter((f: any) => f.properties.rank >= 2);
        status('tides', {
          state: fc.stale ? 'info' : 'ok',
          detail:
            (fc.stale ? `NOAA Tides & Currents is not answering; data as of ${when(fc.fetched_utc)}. ` : '') +
            (flood.length
              ? `${flood.length} tide station(s) at or forecast to reach coastal flood level within 48 h: ${flood.map((f: any) => f.properties.name).join(', ')}. `
              : `No tide station at or forecast to reach coastal flood level in the next 48 h. `) +
            `Forecast = predicted high tide + today's surge; waves are not included.`,
        });
      }, fail('tides'));
    };
    load();
    const t = setInterval(load, 6 * MIN);
    return () => {
      cancel();
      clearInterval(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.tides]);

  // ---------------------------------------------------------------- Storm: FEMA flood zones (NFHL), zoom 9+
  useEffect(() => {
    if (!map) return;
    setLayer('femaZones', null);
    if (!layers.femaZones) return status('femaZones', { state: 'off' });
    setLayer(
      'femaZones',
      L.tileLayer(`${API_BASE}/api/storm/fema/{z}/{x}/{y}.png`, {
        minZoom: 9,
        maxZoom: 19,
        maxNativeZoom: 17,
        opacity: 0.8,
        zIndex: 360,
        attribution: 'Flood zones: FEMA NFHL',
      }),
    );
    const report = () =>
      status('femaZones', map.getZoom() < 9
        ? { state: 'info', detail: 'Zoom in (zoom 9+, about one county) to see FEMA flood zones. Clicking the map gives the zone at any zoom.' }
        : { state: 'ok', detail: 'FEMA effective flood maps: where a 1%-a-year (100-year) or 0.2%-a-year (500-year) flood is expected to reach. Not live: it does not show where water is now.' });
    report();
    map.on('zoomend', report);
    return () => {
      map.off('zoomend', report);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.femaZones]);

  // ---------------------------------------------------------------- Storm: post-fire debris-flow hazard (USGS) + past-hour rain
  useEffect(() => {
    if (!map) return;
    setLayer('debris', null);
    if (!layers.debris) return status('debris', { state: 'off' });
    status('debris', { state: 'loading' });
    let cancel = () => {};
    const renderer = L.canvas({ padding: 0.3 });
    const load = () => {
      cancel();
      cancel = swrJSON('/api/storm/debris-flow', 10 * MIN, (d) => {
        const fc = d.debris;
        const g = L.layerGroup();
        L.geoJSON(fc.perimeters as any, {
          renderer,
          interactive: false,
          style: { color: '#e2e8f0', weight: 1.2, dashArray: '4 3', fill: false },
        } as any).addTo(g);
        L.geoJSON(fc as any, {
          renderer,
          style: (f: any) => {
            const p = f.properties;
            const hot = p.over_r60_50;
            return { color: hot ? '#a21caf' : p.color, weight: hot ? 2.5 : 0.4, fillColor: p.color, fillOpacity: p.hazard >= 2 ? 0.5 : 0.3 };
          },
          onEachFeature: (f: any, l: L.Layer) => {
            const p = f.properties;
            const inh = (mm: number | null) => (mm == null ? '—' : `${fmt(mm / 25.4, 2)} in`);
            l.bindTooltip(
              `<div class="text-xs" style="width:290px;white-space:normal"><b>${esc(p.fire)} burn area</b> <span style="opacity:.7">(fire began ${esc(p.fire_start)})</span><br/>` +
                `Debris-flow hazard: <b>${esc(p.hazard_label)}</b> for a ${esc(p.design_i15)} mm/h (${fmt(p.design_i15 / 25.4, 2)} in/h) 15-min burst: likelihood ${fmt(p.p * 100)}%, volume ≈ ${fmt(p.vol_m3)} m³<br/>` +
                `50% chance of a debris flow at a 15-min rate of ${fmt(p.i15_50)} mm/h (${fmt(p.i15_50 / 25.4, 2)} in/h), or ${inh(p.r60_50)} within an hour<br/>` +
                `Past hour here: <b>${inh(p.rain1h_mm)}</b>${p.over_r60_75 ? ' <b style="color:#f0abfc">above the 75% threshold</b>' : p.over_r60_50 ? ' <b style="color:#f0abfc">above the 50% threshold</b>' : ''}<br/>` +
                `<span style="opacity:.7">USGS post-fire debris-flow assessment · rain NOAA MRMS</span></div>`,
              { sticky: true },
            );
          },
        } as any).addTo(g);
        setLayer('debris', g);
        status('debris', {
          state: fc.stale ? 'info' : fc.basins_over_r60_50 ? 'info' : 'ok',
          detail:
            `${fc.fires.length} recent burn areas with USGS debris-flow assessments (${fc.features.length.toLocaleString()} basins), coloured by hazard for a ${fc.design_i15_mm_h} mm/h burst. ` +
            (fc.rain_valid_utc
              ? fc.basins_over_r60_50
                ? `⚠ ${fc.basins_over_r60_50} basins (outlined purple) had more rain in the past hour (to ${when(fc.rain_valid_utc)}) than their 50% debris-flow threshold. `
                : `No basin's past-hour rain (to ${when(fc.rain_valid_utc)}) reached its 50% threshold. `
              : 'Past-hour rain not available. ') +
            'Short bursts trigger debris flows: follow evacuation orders below burn scars.',
        });
      }, fail('debris'));
    };
    load();
    const t = setInterval(load, 10 * MIN);
    return () => {
      cancel();
      clearInterval(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.debris]);

  // ---------------------------------------------------------------- Building footprints (viewport, zoom >= 15)
  useEffect(() => {
    if (!map) return;
    let cancelled = false;
    const load = () => {
      if (!layers.buildings) {
        setLayer('buildings', null);
        return status('buildings', { state: 'off' });
      }
      if (map.getZoom() < BUILDING_MIN_ZOOM) {
        setLayer('buildings', null);
        return status('buildings', { state: 'info', detail: `Zoom in to level ${BUILDING_MIN_ZOOM}+ to load footprints` });
      }
      const b = map.getBounds();
      status('buildings', { state: 'loading' });
      getJSON(`/api/layers/buildings?bbox=${bboxParam([b.getWest(), b.getSouth(), b.getEast(), b.getNorth()])}`)
        .then((d) => {
          if (cancelled) return;
          const fc = d.buildings;
          setLayer(
            'buildings',
            L.geoJSON(fc, {
              style: () => ({ color: '#10b981', weight: 1, fillColor: '#059669', fillOpacity: 0.4 }),
              onEachFeature: (f, l) =>
                l.bindTooltip(
                  `<div class="text-xs"><b>Building footprint</b><br/>${fmt(f.properties.area_m2)} m² (${fmt(f.properties.area_sqft)} sq ft)<br/><span class="opacity-70">Microsoft US Building Footprints</span></div>`,
                  { sticky: true },
                ),
            }),
          );
          status('buildings', {
            state: 'ok',
            detail: `${fc.features.length.toLocaleString()} footprints${fc.truncated ? ` (sample of ${fc.n_in_view.toLocaleString()} in view)` : ''}`,
          });
        })
        .catch((e) => status('buildings', { state: 'error', detail: String(e.message || e) }));
    };
    load();
    map.on('moveend', load);
    return () => {
      cancelled = true;
      map.off('moveend', load);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, layers.buildings]);

  // ---------------------------------------------------------------- California data cache: one tile layer per layer id
  const geoRefs = useRef<Record<string, L.TileLayer>>({});
  useEffect(() => {
    if (!map) return;
    const cur = geoRefs.current;
    for (const id of Object.keys(cur)) {
      if (!geoLayers.includes(id)) {
        map.removeLayer(cur[id]);
        delete cur[id];
      }
    }
    geoLayers.forEach((id, k) => {
      if (!cur[id]) {
        cur[id] = L.tileLayer(`${API_BASE}/api/geodata/tiles/${id}/{z}/{x}/{y}.png`, {
          maxZoom: 19,
          opacity: geoOpacity,
          zIndex: 300 + k,
          attribution: 'California data cache (see Data sources)',
        }).addTo(map);
      }
      cur[id].setOpacity(geoOpacity);
      cur[id].setZIndex(300 + k); // later-checked layers draw on top
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, geoLayers.join(','), geoOpacity]);

  useEffect(() => {
    if (!map) return;
    const report = () => onZoomChange(map.getZoom());
    report();
    map.on('zoomend', report);
    return () => {
      map.off('zoomend', report);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map]);

  const viewRef = useRef(onViewChange);
  const rightInsetRef = useRef(rightInset); // read when a fire is fitted; panels opening later do not move the map
  useEffect(() => {
    viewRef.current = onViewChange;
    rightInsetRef.current = rightInset;
  });
  useEffect(() => {
    if (!map) return;
    const report = () => {
      const c = map.getCenter();
      viewRef.current?.({ lat: c.lat, lng: c.lng, zoom: map.getZoom() });
    };
    report();
    map.on('moveend', report);
    return () => {
      map.off('moveend', report);
    };
  }, [map]);

  // ---------------------------------------------------------------- Simulated fire (planning scenario)
  useEffect(() => {
    if (!map) return;
    const iso = fireSim?.data?.isochrones;
    if (!fireSim || !iso?.features?.length) {
      setLayer('firesim', null);
      return;
    }
    const hoursOf = (f?: { properties?: { hours?: number } | null }) => f?.properties?.hours ?? 0;
    const feats = [...iso.features].sort((a, b) => hoursOf(a) - hoursOf(b));
    const n = feats.length;
    const rank = new Map<number, number>(feats.map((f, i) => [hoursOf(f), i]));
    const group = L.layerGroup();
    // largest (latest) first, so the earlier hours draw on top of it
    const drawOrder: FeatureCollection = { type: 'FeatureCollection', features: [...feats].reverse() };
    const g = L.geoJSON(drawOrder, {
      style: (f) => {
        const col = hourColor(rank.get(hoursOf(f)) ?? 0, n);
        return { color: col, weight: 1.5, fillColor: col, fillOpacity: 0.35 };
      },
      onEachFeature: (f, l) =>
        l.bindTooltip(
          `Simulated fire after ${fmt(f.properties?.hours, 1)} h: ${fmtHa(f.properties?.area_ha)} ha<br><i>Planning scenario, not a forecast</i>`,
          { sticky: true },
        ),
    });
    g.addTo(group);
    const ign = ignitionOf(fireSim);
    if (ign.movedM > 0) {
      // the picked point had no fuel: show it, and a dashed line to where the fire was started instead
      const moved = `${Math.round(ign.movedM / 10) * 10} m`;
      L.polyline([[fireSim.lat, fireSim.lng], [ign.lat, ign.lng]], { color: '#fde68a', weight: 1.5, dashArray: '4 4', interactive: false }).addTo(group);
      L.circleMarker([fireSim.lat, fireSim.lng], { radius: 4, color: '#fde68a', weight: 2, fill: false })
        .bindTooltip(`Point you picked: no burnable fuel here, so the fire starts ${moved} away`)
        .addTo(group);
    }
    L.circleMarker([ign.lat, ign.lng], { radius: 5, color: '#fff7ed', weight: 2, fillColor: '#dc2626', fillOpacity: 1 })
      .bindTooltip(ign.movedM > 0 ? 'Simulated ignition point (moved to the nearest burnable spot)' : 'Simulated ignition point')
      .addTo(group);
    setLayer('firesim', group);
    const b = g.getBounds().extend([fireSim.lat, fireSim.lng]);
    // a small fire is only a few pixels at z15: allow up to z17; keep it clear of panels on the right (card, assistant)
    const wide = window.matchMedia('(min-width: 768px)').matches;
    const inset = wide ? Math.min(rightInsetRef.current, Math.max(0, map.getSize().x - 160)) : 0;
    if (b.isValid()) map.fitBounds(b.pad(0.25), { maxZoom: 17, paddingTopLeft: [20, 20], paddingBottomRight: [inset + 20, 20] });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, fireSim]);

  // ---------------------------------------------------------------- Click: point query
  useEffect(() => {
    if (!map) return;
    const onClick = (e: L.LeafletMouseEvent) => {
      const { lat, lng } = e.latlng;
      const c = clickRefs.current;
      if (c.marker) map.removeLayer(c.marker);
      if (c.circle) map.removeLayer(c.circle);
      c.marker = L.marker([lat, lng], {
        icon: L.divIcon({
          className: '',
          iconSize: [18, 18],
          iconAnchor: [9, 9],
          html: '<div style="width:18px;height:18px;border-radius:9px;background:#f97316;border:3px solid #fde68a"></div>',
        }),
      }).addTo(map);
      onSelectLocation({ loading: true, center: { lat, lng } });
      getJSON('/api/query-corridor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ lat, lng, radius_feet: 130 }),
      })
        .then((d) => {
          onSelectLocation(d.data);
          c.circle = L.circle([lat, lng], {
            radius: d.data.wind_adjusted_major_radius_meters || d.data.radius_meters,
            color: '#f97316',
            weight: 2,
            fillColor: '#ea580c',
            fillOpacity: 0.25,
            dashArray: '4 6',
          }).addTo(map);
        })
        .catch((err) => onSelectLocation({ error: String(err.message || err), center: { lat, lng } }));
    };
    map.on('click', onClick);
    return () => {
      map.off('click', onClick);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map]);

  // ---------------------------------------------------------------- Commands from outside (hazard switch, address search)
  useEffect(() => {
    if (!map || !command) return;
    const ll = L.latLng(command.lat, command.lng);
    if (command.kind === 'fly') {
      map.flyTo(ll, command.zoom ?? map.getZoom(), { duration: 1.2 });
      return;
    }
    map.flyTo(ll, Math.max(command.zoom ?? 14, map.getZoom()), { duration: 1.2 });
    map.once('moveend', () => map.fire('click', { latlng: ll }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, command?.t]);

  return (
    <div className="w-full h-full relative">
      <div id="leaflet-map" className="w-full h-full z-10" />
    </div>
  );
}
