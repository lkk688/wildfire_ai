# Running the map as a public website

These files put the hazard map online at one subdomain (here `hazardmap.forgengi.org`), with Caddy in front for HTTPS:

```
visitor ──HTTPS──> Caddy :443 ──/api/*, /static/*──> FastAPI backend 127.0.0.1:8000
                              └─everything else────> Next.js site    127.0.0.1:3000
```

The site and the API share one domain, so the browser makes no cross-site requests.

| File | What it is |
|---|---|
| `Caddyfile` | Reverse proxy and automatic HTTPS certificate |
| `hazardmap-api.service`, `hazardmap-web.service` | systemd services: start on boot, restart after a crash |
| `hazardmap.env.example` | Settings and keys; copy to `/etc/hazardmap/hazardmap.env` |
| `requirements-server.txt` | Python packages for the backend |
| `sync_data.sh` | Copies the California data cache to the server (about 30 GB) |

## Modules

The app is split into modules that each deployment switches on or off. Set the same list for the backend
(`HAZARDMAP_MODULES` in the env file) and the frontend (`NEXT_PUBLIC_HAZARDMAP_MODULES` when building):

| Module | What it adds | Public site |
|---|---|---|
| `map` | Hazard map, live layers, location summary, address search (always on) | on |
| `copilot` | AI Hazard Copilot; calls a paid language-model API, capped per visitor and per day | your choice |
| `partner` | Bellwether partner data | **never** |
| `vision` | VLM evaluation view; calls paid vision models | off for now |
| `assistant` | AI assistant window embedded from forgengi.org, and the fire-spread button that runs through it (frontend only) | your choice |

The API of a module that is off answers 404, and its tab, buttons and texts are left out of the site. With no list set
(a developer machine) everything is on except `assistant`.

`assistant` works only on a `*.forgengi.org` address (the window keeps its sign-in in forgengi.org storage). If the
site sends a Content-Security-Policy, it must allow `frame-src https://forgengi.org`. The window is loaded only when a
visitor opens it. On a developer machine, point `NEXT_PUBLIC_ASSISTANT_ORIGIN` at a local assistant to switch it on.

## Server

The map needs a server that keeps running and has the data on its own disk, so not a serverless host. Sizes measured
on the development machine:

- **Disk:** about 30 GB of data plus the app; take **80–100 GB**.
- **Memory:** backend about 1–1.5 GB, website about 0.2 GB. **4 GB** is enough; 8 GB leaves room.
- **CPU:** 2 vCPU. The work is mostly waiting on public data services; only drawing map tiles uses CPU.
- Ubuntu 24.04 LTS, Python 3.11 or newer, Node.js 20 or newer.

## First install

```bash
# On the server, as a user with sudo
sudo adduser --system --group --home /srv/hazardmap hazardmap
sudo apt install -y python3-venv rsync caddy        # Caddy: https://caddyserver.com/docs/install
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo bash - && sudo apt install -y nodejs

sudo -u hazardmap git clone https://github.com/<owner>/<repo>.git /srv/hazardmap/app
sudo -u hazardmap python3 -m venv /srv/hazardmap/venv
sudo -u hazardmap /srv/hazardmap/venv/bin/pip install -r /srv/hazardmap/app/deploy/requirements-server.txt

sudo mkdir -p /etc/hazardmap
sudo cp /srv/hazardmap/app/deploy/hazardmap.env.example /etc/hazardmap/hazardmap.env
sudo chmod 600 /etc/hazardmap/hazardmap.env && sudo nano /etc/hazardmap/hazardmap.env   # contact, keys

# From the development machine: copy the data (the partner rasters are not copied)
deploy/sync_data.sh you@server

# Website build. The modules must match HAZARDMAP_MODULES. An empty API base means "same domain".
cd /srv/hazardmap/app/frontend
sudo -u hazardmap npm ci
sudo -u hazardmap env NEXT_PUBLIC_HAZARDMAP_MODULES=map,copilot NEXT_PUBLIC_API_BASE= \
  NEXT_PUBLIC_SITE_URL=https://hazardmap.forgengi.org npm run build

sudo cp /srv/hazardmap/app/deploy/hazardmap-*.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now hazardmap-api hazardmap-web
sudo cp /srv/hazardmap/app/deploy/Caddyfile /etc/caddy/Caddyfile && sudo systemctl reload caddy
```

DNS: add an `A` record `hazardmap` → the server's IP at the DNS host of `forgengi.org`. Caddy gets the certificate
once the name resolves. To share a server with another site, add this site block to that server's Caddyfile instead
of replacing it.

## Updating

```bash
cd /srv/hazardmap/app && sudo -u hazardmap git pull
sudo -u hazardmap /srv/hazardmap/venv/bin/pip install -r deploy/requirements-server.txt
cd frontend && sudo -u hazardmap npm ci && sudo -u hazardmap env NEXT_PUBLIC_HAZARDMAP_MODULES=map,copilot \
  NEXT_PUBLIC_API_BASE= NEXT_PUBLIC_SITE_URL=https://hazardmap.forgengi.org npm run build
sudo systemctl restart hazardmap-api hazardmap-web
```

Stop the website service before building and start it after; building under a running site serves a page without
styles for a moment.

Vector layers built before 2027-01 are in the old file layout (large row groups, no Hilbert order). The backend
reads them by bbox either way, but much faster after a one-time rewrite, with no download and no tile change (about
10 s, peak about 3 GB, so run it while memory is free):

```bash
sudo -u hazardmap /srv/hazardmap/venv/bin/python -m backend.geodata.build regroup
```

Memory: the backend keeps no whole vector layer in memory, gives freed memory back every 5 minutes and after big
reads (`MEMORY_TRIM=0` switches the timer off), and runs with `MALLOC_ARENA_MAX=2` (in the unit file).

## Housekeeping

The backend writes overlay images to `backend/static/` and FEMA tiles to `backend/cache/fema_nfhl/`. Both refill on
demand; prune old files daily (`sudo crontab -u hazardmap -e`). The NOAA weather cache prunes itself.

```
17 4 * * * find /srv/hazardmap/app/backend/static -name '*.png' -mtime +3 -delete
27 4 * * * find /srv/hazardmap/app/backend/cache/fema_nfhl -type f -mtime +14 -delete
```

Health check for an uptime monitor: `https://hazardmap.forgengi.org/api/health` (lists the modules that are on).

## Request limits

Per visitor IP (backend/deployment.py): AI Copilot 6 a minute and 40 a day, plus `HAZARDMAP_COPILOT_DAILY` for the
whole site; fire-spread scenarios 4 a minute; location summary, storm summary and address search 30 a minute each;
everything else 1500 a minute. Over a limit the API answers 429 with `Retry-After`.

A free Cloudflare proxy in front adds caching of map tiles and protection from floods of requests; uncomment the
`trusted_proxies` block in the Caddyfile so the limits still see the visitor's IP.

## Service API (`/service/v1`)

The backend also offers its tools as a token-protected service API under `/service/v1`:
`GET /service/v1/health` (no token), `GET /service/v1/manifest` and `POST /service/v1/tools/{name}` (token). The
tools are registered in `backend/service/tools.py`; the manifest and the executor both read that one registry.
Partner data is never part of the manifest or of any result, whatever `HAZARDMAP_MODULES` says.

- Set `LAB_SERVICE_TOKEN` in the server's environment file (the owner generates it, e.g. `openssl rand -hex 32`,
  and never commits it). Without it the token routes answer 503.
- `/service/` is not public. The public web server forwards `/api/` and `/static/`, not `/service/`. Public check: `https://hazardmap.forgengi.org/service/v1/manifest` must answer 404.
- The per-IP limits above apply to the public `/api/*` only; the caller limits its own users. Heavy tools
  (`fire_spread`) run at most 2 at a time here; a third call gets 429 with `Retry-After`.
- Tests: `python -m pytest tests/ -q` (needs `pytest` and `httpx`; outside sources are faked, no network).
