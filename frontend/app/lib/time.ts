// Timestamps from the API are UTC ISO strings; people read them in their own time zone.
export const localTime = (v?: string | null) =>
  v ? new Date(v).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) : '—';
