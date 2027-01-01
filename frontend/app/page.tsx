'use client';

import React, { useState, useEffect, useCallback } from 'react';
import dynamic from 'next/dynamic';
import { Map, Eye, Sparkles, HelpCircle, MousePointerClick, X, SlidersHorizontal } from 'lucide-react';
import Sidebar from './components/Sidebar';
import CorridorMetricsCard from './components/CorridorMetricsCard';
import RiskDriversChart from './components/RiskDriversChart';
import DataCatalogModal from './components/DataCatalogModal';
import ModelEvaluationModal from './components/ModelEvaluationModal';
import AICopilotDrawer from './components/AICopilotDrawer';
import GuideModal from './components/GuideModal';
import MapLegend from './components/MapLegend';
import TimeSlider from './components/TimeSlider';
import PlaceSearch from './components/PlaceSearch';
import { WeatherStore } from './lib/weatherStore';
import type { WxVar } from './lib/weatherVars';
import { REGIONS } from './lib/api';
import { MODULES } from './lib/modules';
import type { LayerToggles, RainHours, MapCommand } from './components/MapView';
import type { LayerState } from './lib/api';

// Loaded only when the VLM view is opened (and never in builds without the vision module).
const VisionBenchmarkView = dynamic(() => import('./components/VisionBenchmarkView'));

const MapView = dynamic(() => import('./components/MapView'), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full bg-slate-950 flex flex-col items-center justify-center text-slate-400 gap-3">
      <div className="w-8 h-8 border-4 border-orange-500 border-t-transparent rounded-full animate-spin" />
      <span className="text-sm font-medium">Loading map...</span>
    </div>
  ),
});


// Layer sets for the hazard switch at the top of the sidebar
const FIRE_LAYERS: LayerToggles = {
  // Without the partner layer, CAL FIRE hazard zones are the fire layer people see first.
  perimeters: true, hotspots: true, fuel: true, slope: false, buildings: true, ndvi: false, fhsz: !MODULES.partner, wrc: false,
  wind: true, alerts: true, rain: false, gauges: true, roads: true, caltrans: true, tides: true, femaZones: false, debris: false,
};
const STORM_LAYERS: LayerToggles = {
  perimeters: false, hotspots: false, fuel: false, slope: false, buildings: false, ndvi: false, fhsz: false, wrc: false,
  wind: false, alerts: true, rain: true, gauges: true, roads: true, caltrans: true, tides: true, femaZones: false, debris: true,
};
export type Hazard = 'wildfire' | 'storm';

export default function Home() {
  const [appMode, setAppMode] = useState<'map' | 'vision'>('map');


  const [activeLayer, setActiveLayer] = useState<'1yr' | '5yr' | 'none'>(MODULES.partner ? '1yr' : 'none');
  const [selectedRegion, setSelectedRegion] = useState<string>('san_bruno');
  const [layers, setLayers] = useState<LayerToggles>(FIRE_LAYERS);
  const [hazard, setHazardState] = useState<Hazard>('wildfire');
  const [command, setCommand] = useState<MapCommand | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false); // phones: the sidebar slides in over the map
  // Observed-rainfall period for the storm layer (?rain=24)
  const [rainHours, setRainHours] = useState<RainHours>(24);
  const [layerStatus, setLayerStatus] = useState<Record<string, LayerState>>({});
  // Hourly weather: one tile store for the map layers and the time slider; hour null = now
  const [wxStore] = useState(() => new WeatherStore());
  const [wxHour, setWxHour] = useState<number | null>(null);
  const [wxField, setWxField] = useState<WxVar | 'none'>('none');
  const [opacity, setOpacity] = useState<number>(0.75);
  // California data cache layers (backend/geodata), drawn as map tiles; ?geo=fuel_model,ignitions
  const [geoLayers, setGeoLayers] = useState<string[]>([]);
  const [geoOpacity, setGeoOpacity] = useState<number>(0.8);
  const [mapZoom, setMapZoom] = useState<number>(13);
  const [selectedCorridorData, setSelectedCorridorData] = useState<any>(null);
  const [layerStats, setLayerStats] = useState<any>(null);
  const [isDataCatalogOpen, setIsDataCatalogOpen] = useState<boolean>(false);
  const [isModelEvalOpen, setIsModelEvalOpen] = useState<boolean>(false);
  const [initialView, setInitialView] = useState<{ lat: number; lng: number; zoom: number } | null>(null);
  const [ready, setReady] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);
  const [hintDismissed, setHintDismissed] = useState(false);
  const GUIDE_KEY = 'wildfire_ai_guide_seen_v1';
  // Switch between the wildfire and the storm & flood view: a preset of layers and a map scale that suits it.
  const setHazard = useCallback(
    (h: Hazard) => {
      setHazardState(h);
      const c = (REGIONS[selectedRegion] || REGIONS.san_bruno).center;
      if (h === 'storm') {
        setLayers(STORM_LAYERS);
        setActiveLayer('none');
        setWxField('none');
        setWxHour(null);
        setGeoLayers([]);
        setCommand({ kind: 'fly', lat: c[0], lng: c[1], zoom: 9, t: Date.now() });
      } else {
        setLayers(FIRE_LAYERS);
        setActiveLayer('1yr');
        setCommand({ kind: 'fly', lat: c[0], lng: c[1], zoom: 13, t: Date.now() });
      }
    },
    [selectedRegion],
  );
  const closeGuide = useCallback(() => {
    setGuideOpen(false);
    try {
      localStorage.setItem(GUIDE_KEY, '1');
    } catch {
      /* storage unavailable: the guide simply shows again next time */
    }
  }, []);

  // Shareable views: ?mode=vision | ?region=santa_cruz&layers=fhsz,slope&bw=5yr&lat=37.1&lng=-122.1&z=15
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (MODULES.vision && (params.get('mode') === 'vision' || params.get('case'))) setAppMode('vision');
    const r = params.get('region');
    if (r) setSelectedRegion(r);
    const bw = params.get('bw');
    if (MODULES.partner && (bw === '1yr' || bw === '5yr' || bw === 'none')) setActiveLayer(bw);
    if (params.get('hazard') === 'storm') {
      setHazardState('storm');
      setLayers(STORM_LAYERS);
      setActiveLayer('none');
      if (!params.has('lat')) {
        const c = (REGIONS[r || 'san_bruno'] || REGIONS.san_bruno).center;
        setInitialView({ lat: c[0], lng: c[1], zoom: 9 });
      }
    }
    const ls = params.get('layers');
    if (ls !== null) {
      const on = new Set(ls.split(',').filter(Boolean));
      setLayers((prev) => Object.fromEntries(Object.keys(prev).map((k) => [k, on.has(k)])) as LayerToggles);
    }
    const rh = Number(params.get('rain'));
    if ([1, 6, 24, 72].includes(rh)) setRainHours(rh as RainHours);
    const geo = params.get('geo');
    if (geo) setGeoLayers(geo.split(',').filter(Boolean));
    const lat = parseFloat(params.get('lat') || ''), lng = parseFloat(params.get('lng') || ''), z = parseInt(params.get('z') || '', 10);
    if (MODULES.partner && params.get('panel') === 'eval') setIsModelEvalOpen(true);
    if (params.get('panel') === 'sources') setIsDataCatalogOpen(true);
    if (Number.isFinite(lat) && Number.isFinite(lng)) setInitialView({ lat, lng, zoom: Number.isFinite(z) ? z : 14 });
    // First visit: show the guide, unless the link points somewhere specific (?guide=1 forces it, ?guide=0 hides it).
    let seen = false;
    try {
      seen = localStorage.getItem(GUIDE_KEY) === '1';
    } catch {
      seen = false;
    }
    const deepLink = ['case', 'lat', 'panel', 'layers', 'mode', 'geo', 'hazard'].some((k) => params.has(k));
    const g = params.get('guide');
    if (g === '1' || (g !== '0' && !seen && !deepLink)) setGuideOpen(true);
    setReady(true);
  }, []);

  const updateStatus = useCallback(
    (id: string, s: LayerState) => setLayerStatus((prev) => ({ ...prev, [id]: s })),
    [],
  );

  return (
    <main className="flex w-screen h-screen overflow-hidden bg-slate-950 relative">
      {/* Floating Application Mode Switcher (Global Top Navigation) */}
      <div className="absolute top-2 md:top-4 right-2 md:right-auto md:left-1/2 md:-translate-x-1/2 z-40 bg-slate-900/90 backdrop-blur-xl border border-slate-700/80 p-1 rounded-2xl shadow-2xl flex items-center gap-1">
        {/* With a single view there is nothing to switch to, so the tab only shows next to the vision tab */}
        {MODULES.vision && (
        <button
          id="nav-btn-map"
          onClick={() => setAppMode('map')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold transition-all cursor-pointer ${
            appMode === 'map'
              ? 'bg-gradient-to-r from-orange-500 to-rose-600 text-white shadow-lg shadow-orange-500/30'
              : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
          }`}
        >
          <Map className="w-3.5 h-3.5" />
          <span className="hidden md:inline">Risk Map (live data)</span>
          <span className="md:hidden">Map</span>
        </button>
        )}

        {MODULES.vision && (
        <button
          id="nav-btn-vision"
          onClick={() => setAppMode('vision')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold transition-all cursor-pointer relative ${
            appMode === 'vision'
              ? 'bg-gradient-to-r from-purple-600 to-indigo-600 text-white shadow-lg shadow-purple-500/30'
              : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
          }`}
        >
          <Eye className="w-3.5 h-3.5 text-purple-300" />
          <span className="hidden md:inline">VLM Evaluation (held-out fires)</span>
          <span className="md:hidden">AI eval</span>
        </button>
        )}

        <button
          id="nav-btn-guide"
          onClick={() => setGuideOpen(true)}
          className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-bold text-slate-300 hover:text-white hover:bg-slate-800/60 cursor-pointer"
          title="How to use this site"
        >
          <HelpCircle className="w-3.5 h-3.5 text-sky-300" />
          <span className="hidden md:inline">Guide</span>
        </button>
      </div>

      {/* Conditionally Render Map Application vs Vision Application */}
      {appMode === 'map' ? (
        <>
          {/* Sidebar Controls: a column on desktop, a panel that slides in over the map on phones */}
          {sidebarOpen && <div className="md:hidden fixed inset-0 z-[1400] bg-black/50" onClick={() => setSidebarOpen(false)} />}
          <div className={`${sidebarOpen ? 'fixed inset-y-0 left-0 z-[1500] flex' : 'hidden'} md:static md:z-auto md:flex`}>
          <Sidebar
            hazard={hazard}
            setHazard={setHazard}
            onClose={() => setSidebarOpen(false)}
            activeLayer={activeLayer}
            setActiveLayer={setActiveLayer}
            selectedRegion={selectedRegion}
            setSelectedRegion={setSelectedRegion}
            layers={layers}
            setLayers={setLayers}
            layerStatus={layerStatus}
            opacity={opacity}
            setOpacity={setOpacity}
            layerStats={layerStats}
            onOpenDataCatalog={() => setIsDataCatalogOpen(true)}
            onOpenModelEvaluation={() => setIsModelEvalOpen(true)}
            onSwitchToVision={MODULES.vision ? () => setAppMode('vision') : undefined}
            wxField={wxField}
            setWxField={setWxField}
            geoLayers={geoLayers}
            setGeoLayers={setGeoLayers}
            geoOpacity={geoOpacity}
            setGeoOpacity={setGeoOpacity}
            mapZoom={mapZoom}
            rainHours={rainHours}
            setRainHours={setRainHours}
          />
          </div>

          {/* Main Interactive Map View */}
          <div className="flex-1 h-full relative">
            {ready && <MapView
              initialView={initialView}
              activeLayer={activeLayer}
              selectedRegion={selectedRegion}
              layers={layers}
              opacity={opacity}
              onSelectLocation={(data) => {
                setSelectedCorridorData(data);
                setHintDismissed(true);
              }}
              onLayerStatsUpdate={(stats) => setLayerStats(stats)}
              onLayerStatus={updateStatus}
              wxStore={wxStore}
              wxHour={wxHour}
              wxField={wxField}
              geoLayers={geoLayers}
              geoOpacity={geoOpacity}
              onZoomChange={setMapZoom}
              rainHours={rainHours}
              command={command}
            />}

            {/* Phones: open the sidebar */}
            <button
              id="open-sidebar"
              onClick={() => setSidebarOpen(true)}
              className="md:hidden absolute top-2 left-2 z-[600] flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900/95 border border-slate-700/80 text-xs font-bold text-slate-100 shadow-2xl cursor-pointer"
            >
              <SlidersHorizontal className="w-4 h-4 text-orange-400" /> Layers
            </button>

            {/* Address / place search */}
            <div className="absolute z-[550] top-14 left-2 right-2 md:top-[68px] md:left-auto md:right-auto md:inset-x-0 md:mx-auto md:w-[340px]">
              <PlaceSearch
                onPick={(h) => {
                  setHintDismissed(true);
                  setSidebarOpen(false);
                  setCommand({ kind: 'query', lat: h.lat, lng: h.lng, zoom: 14, t: Date.now() });
                }}
              />
            </div>

            {(layers.wind || wxField !== 'none' || (layers.alerts && hazard !== 'storm')) && (
              <TimeSlider
                store={wxStore}
                hour={wxHour}
                setHour={setWxHour}
                field={wxField}
                center={{
                  lat: (REGIONS[selectedRegion] || REGIONS.san_bruno).center[0],
                  lng: (REGIONS[selectedRegion] || REGIONS.san_bruno).center[1],
                  name: (REGIONS[selectedRegion] || REGIONS.san_bruno).name.split(' (')[0],
                }}
              />
            )}

            <MapLegend activeLayer={activeLayer} layers={layers} layerStatus={layerStatus} wxField={wxField} geoLayers={geoLayers} />

            {/* First-time hint: the point query is the most useful thing on the map */}
            {!selectedCorridorData && !hintDismissed && (
              <div id="map-hint" className="hidden md:flex absolute top-[120px] left-1/2 -translate-x-1/2 z-[500] items-center gap-2 pl-3 pr-1.5 py-1.5 rounded-full bg-orange-500/95 text-white text-xs font-semibold shadow-xl pointer-events-auto">
                <MousePointerClick className="w-4 h-4" />
                <span>Click anywhere on the map to see everything known about that spot</span>
                <button onClick={() => setHintDismissed(true)} aria-label="Dismiss hint" className="p-0.5 rounded-full hover:bg-white/20 cursor-pointer">
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {/* Point query panel (real data at the clicked location) */}
            <CorridorMetricsCard
              data={selectedCorridorData}
              onClose={() => setSelectedCorridorData(null)}
              storm={hazard === 'storm'}
              showPartner={activeLayer !== 'none'}
            />

            {/* Aggregated Top Risk Factors Bar Chart */}
            {activeLayer !== 'none' && (
              <div className="hidden md:block">
                <RiskDriversChart region={selectedRegion} raised={layers.wind || layers.alerts || wxField !== 'none'} />
              </div>
            )}
          </div>

          {/* Multi-Source Data Documentation Modal */}
          <DataCatalogModal
            isOpen={isDataCatalogOpen}
            onClose={() => setIsDataCatalogOpen(false)}
            region={selectedRegion}
          />

          {/* Off-the-Shelf Model Evaluation & Gap Analysis Modal */}
          {MODULES.partner && <ModelEvaluationModal
            isOpen={isModelEvalOpen}
            onClose={() => setIsModelEvalOpen(false)}
            selectedRegion={selectedRegion}
          />}
        </>
      ) : MODULES.vision ? (
        /* Dedicated VLM Vision & Physical Fire Reasoning Application */
        <VisionBenchmarkView onSwitchToMap={() => setAppMode('map')} />
      ) : null}

      <GuideModal
        open={guideOpen}
        onClose={closeGuide}
        onGo={(m) => {
          if (m === 'storm') {
            setAppMode('map');
            setHazard('storm');
          } else setAppMode(m === 'vision' && !MODULES.vision ? 'map' : m);
          closeGuide();
        }}
      />

      {/* Floating AI Hazard Copilot (Accessible in both Map and Vision modes) */}
      {MODULES.copilot && <AICopilotDrawer selectedRegion={selectedRegion} />}
    </main>
  );
}



