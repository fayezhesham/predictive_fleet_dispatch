"use client";
import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

const COLORS = ["#16a34a", "#2563eb", "#dc2626", "#7c3aed"]; // idle, to restaurant, at restaurant, delivering
const icon = (n, hot) =>
  L.divIcon({ className: "", iconSize: [26, 26], html: `<div class="kitchen ${hot ? "hot" : ""}">${n}</div>` });

// Position [lat, lng] along a street polyline at fraction f (0..1) of its length.
function along(pts, f) {
  if (!pts || !pts.length) return [0, 0];
  if (pts.length === 1) return pts[0];
  const k = Math.cos((pts[0][0] * Math.PI) / 180);
  const len = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const d = Math.hypot(pts[i][0] - pts[i - 1][0], (pts[i][1] - pts[i - 1][1]) * k);
    len.push(d);
    total += d;
  }
  let want = f * total;
  for (let i = 0; i < len.length; i++) {
    if (want <= len[i] || i === len.length - 1) {
      const u = len[i] ? Math.min(want / len[i], 1) : 0;
      return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u];
    }
    want -= len[i];
  }
  return pts[pts.length - 1];
}

// Driver state at time x: [position, state, active segment index]
function locate(drv, x) {
  let cur = drv.start;
  for (let i = 0; i < drv.segs.length; i++) {
    const [t0, t1, st, pts] = drv.segs[i];
    if (x < t0) break;
    if (x < t1) return [along(pts, t1 > t0 ? (x - t0) / (t1 - t0) : 1), st, i];
    if (pts && pts.length) cur = pts[pts.length - 1];
  }
  return [cur, 0, -1];
}

export default function CityMap({ data, view, x }) {
  const el = useRef(null);
  const S = useRef({});

  useEffect(() => { // create the map once
    const map = L.map(el.current).setView([31.0409, 31.3785], 14);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "© OpenStreetMap contributors", maxZoom: 19,
    }).addTo(map);
    S.current = { map, rest: [], drv: [], route: [] };
    return () => map.remove();
  }, []);

  useEffect(() => { // new simulation: rebuild all markers
    const s = S.current;
    if (!data || !s.map) return;
    [...s.rest, ...s.drv, ...s.route].forEach((m) => m.remove());
    s.map.setView(data.center, 14);
    s.rest = data.restaurants.map((r) => L.marker([r.lat, r.lng], { icon: icon(0, r.hot) }).bindTooltip(r.name).addTo(s.map));
    s.cnt = data.restaurants.map(() => -1);
    const n = data.algos.baseline.drivers.length;
    s.route = Array.from({ length: n }, () => L.polyline([], { weight: 4, opacity: 0.55 }).addTo(s.map));
    s.drv = Array.from({ length: n }, () => L.circleMarker([0, 0], { radius: 7, weight: 2, color: "#fff", fillOpacity: 1 }).addTo(s.map));
    s.seg = Array(n).fill(-2);
    s.view = null;
  }, [data]);

  useEffect(() => { // draw the selected policy at simulated time x
    const s = S.current;
    const a = data && data.algos[view];
    if (!a || !s.drv.length) return;
    if (s.view !== view) { s.view = view; s.seg.fill(-2); }
    a.drivers.forEach((d, k) => {
      const [ll, st, si] = locate(d, x);
      s.drv[k].setLatLng(ll).setStyle({ fillColor: COLORS[st] });
      if (si !== s.seg[k]) {
        s.seg[k] = si;
        const seg = d.segs[si];
        s.route[k].setLatLngs(seg && seg[3].length > 1 ? seg[3] : []).setStyle({ color: COLORS[st] });
      }
    });
    const q = data.restaurants.map(() => 0);
    data.orders.forEach((o) => {
      if (o.t <= x && x < o.ready) q[o.r]++;
    });
    q.forEach((n, k) => {
      if (n !== s.cnt[k]) { s.cnt[k] = n; s.rest[k].setIcon(icon(n, data.restaurants[k].hot)); }
    });
  }, [data, view, x]);

  return <div ref={el} className="map" />;
}
