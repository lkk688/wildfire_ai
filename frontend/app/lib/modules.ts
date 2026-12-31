// Which parts of the app this build includes. Set NEXT_PUBLIC_HAZARDMAP_MODULES at build time, e.g. "map,copilot" for the
// public site; unset means everything (developer machine). Must match HAZARDMAP_MODULES on the backend.
//   map      the hazard map (always on)
//   copilot  the AI Hazard Copilot
//   partner  Bellwether partner data (never on a public site)
//   vision   the VLM evaluation view
const RAW = process.env.NEXT_PUBLIC_HAZARDMAP_MODULES;
const ON = new Set(
  RAW ? ['map', ...RAW.split(',').map((s) => s.trim().toLowerCase()).filter(Boolean)] : ['map', 'copilot', 'partner', 'vision'],
);

export const MODULES = {
  copilot: ON.has('copilot'),
  partner: ON.has('partner'),
  vision: ON.has('vision'),
};

// A public deployment (some module switched off) shows the research-project notice.
export const PUBLIC_SITE = Boolean(RAW);
