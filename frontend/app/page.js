"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";

const CityMap = dynamic(() => import("./Map"), { ssr: false });
const API = process.env.NEXT_PUBLIC_API || "http://localhost:8000";
const START_HOUR = 19; // cosmetic: the simulated clock starts at 19:00
const NAMES = { baseline: "Nearest-driver baseline", predictive: "Predictive dispatch" };
const COLOR = { baseline: "#dc2626", predictive: "#16a34a" };
const SPEEDS = [1, 2, 5, 10, 25, 50, 100, 250, 500];
const EVIDENCE_RUNS = 10;

const PRESETS = {
  "Off-peak": { drivers: 12, restaurants: 8, orders: 50, hot: 0, traffic: 1.1 },
  "Dinner rush": { drivers: 10, restaurants: 8, orders: 100, hot: 2, traffic: 1.4 },
  "Kitchen overload": { drivers: 8, restaurants: 8, orders: 80, hot: 1, traffic: 1.3 },
  "City congestion": { drivers: 12, restaurants: 8, orders: 90, hot: 0, traffic: 2 },
};
const GROUPS = [ // [key, label, min, max, step]
  ["Demand & fleet", [["drivers", "Drivers", 1, 30, 1], ["restaurants", "Restaurants", 3, 15, 1], ["orders", "Orders in one hour", 10, 200, 5]]],
  ["Real-world friction", [["hot", "Overloaded kitchens", 0, 3, 1], ["traffic", "Traffic multiplier (×)", 1, 2.5, 0.1]]],
];
const KPIS = [ // key, label, unit, lower is better?
  ["avg_delivery", "Average delivery time", "min", true],
  ["p90_delivery", "90th-percentile delivery time", "min", true],
  ["avg_driver_idle", "Driver idle wait per order", "min", true],
  ["avg_food_cold", "Food waiting for driver per order", "min", true],
  ["on_time", "Delivered within 45 min", "%", false],
  ["throughput", "Orders per driver-hour", "", false],
];

const clock = (x) => {
  const s = START_HOUR * 3600 + Math.floor(x);
  const p = (n) => String(n).padStart(2, "0");
  return `${p(Math.floor(s / 3600) % 24)}:${p(Math.floor(s / 60) % 60)}:${p(s % 60)}`;
};

// Cumulative stats for one policy at time x
function stats(data, a, x) {
  let n = 0, idle = 0, cold = 0;
  data.orders.forEach((o, i) => {
    const r = a.res[i];
    if (!r) return;
    const arr = r[0];
    if (r[2] <= x) n++;
    idle += Math.min(Math.max(x - arr, 0), Math.max(o.ready - arr, 0));   // courier standing at the restaurant
    cold += Math.min(Math.max(x - o.ready, 0), Math.max(arr - o.ready, 0)); // food waiting for the courier
  });
  return { n, idle: idle / 60, cold: cold / 60 };
}

function Chart({ title, series, field, x, T }) {
  const W = 300, H = 90;
  const all = Object.values(series).flat().map((s) => s[field]);
  const max = Math.max(1e-9, ...all);
  const pts = (arr) => arr.map((s, i) => `${(i / (arr.length - 1)) * W},${H - (s[field] / max) * (H - 8) - 4}`).join(" ");
  return (
    <div>
      <div className="muted">{title}</div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ background: "#f8fafc", borderRadius: 6 }}>
        {Object.keys(series).map((k) => <polyline key={k} points={pts(series[k])} fill="none" stroke={COLOR[k]} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />)}
        <line x1={(x / Math.max(T, 1)) * W} x2={(x / Math.max(T, 1)) * W} y1="0" y2={H} stroke="#0f172a" strokeDasharray="3" />
      </svg>
    </div>
  );
}

export default function Home() {
  const [p, setP] = useState({ ...PRESETS["Dinner rush"], seed: 1 });
  const [data, setData] = useState(null);
  const [view, setView] = useState("predictive");
  const [x, setX] = useState(0);
  const [play, setPlay] = useState(false);
  const [speed, setSpeed] = useState(10);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [ev, setEv] = useState(null);
  const [model, setModel] = useState(null);
  const [evBusy, setEvBusy] = useState(false);
  const reqRef = useRef(0);

  async function run(params = p) {
    const id = ++reqRef.current;
    setBusy(true); setErr(""); setPlay(false); setEv(null);
    try {
      const r = await fetch(`${API}/simulate`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) });
      if (!r.ok) {
        let detail = r.status;
        try { detail = (await r.json()).detail || r.status; } catch {}
        throw new Error(detail);
      }
      const json = await r.json();
      if (id !== reqRef.current) return;
      setData(json); setX(0); setPlay(true);
    } catch (e) {
      if (id !== reqRef.current) return;
      setErr(`Simulation failed: ${e.message}. Is the backend running on ${API}? See README.`);
    }
    if (id === reqRef.current) setBusy(false);
  }
  useEffect(() => { fetch(`${API}/model`).then((r) => r.json()).then(setModel).catch(() => {}); run(); }, []); // run once on load

  useEffect(() => { // real-time clock scaled by the speed multiplier
    if (!play || !data) return;
    let last = performance.now();
    const id = setInterval(() => {
      const now = performance.now();
      setX((v) => Math.min(v + ((now - last) / 1000) * speed, data.horizon));
      last = now;
    }, 40);
    return () => clearInterval(id);
  }, [play, data, speed]);
  useEffect(() => { if (data && x >= data.horizon) setPlay(false); }, [x, data]);

  const series = useMemo(() => {
    if (!data) return null;
    const xs = Array.from({ length: 61 }, (_, i) => (i / 60) * data.horizon);
    return Object.fromEntries(Object.keys(NAMES).map((k) => [k, xs.map((t) => stats(data, data.algos[k], t))]));
  }, [data]);

  async function runEvidence() {
    setEvBusy(true); setErr("");
    try {
      const r = await fetch(`${API}/evidence?runs=${EVIDENCE_RUNS}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(p) });
      if (!r.ok) {
        let detail = r.status;
        try { detail = (await r.json()).detail || r.status; } catch {}
        throw new Error(detail);
      }
      setEv(await r.json());
    } catch (e) { setErr(`Evidence run failed: ${e.message}`); }
    setEvBusy(false);
  }
  const apply = (np) => { setP(np); run(np); };
  const chg = (key) => {
    const b = data.algos.baseline.kpi[key], q = data.algos.predictive.kpi[key];
    if (!b) return null;
    const v = Math.round(100 * (1 - q / b));
    return v === 0 ? "unchanged" : `${Math.abs(v)}% ${v > 0 ? "lower" : "higher"}`;
  };
  const live = data && Object.fromEntries(Object.keys(NAMES).map((k) => [k, stats(data, data.algos[k], x)]));

  return (
    <main className="app">
      <aside className="panel">
        <h1>Predictive Fleet Dispatch</h1>
        <p className="muted">
          Mansoura street network and real restaurants (OpenStreetMap). Two policies run on identical orders, kitchens and couriers.<br />
          <b>Baseline:</b> nearest courier, sent the moment an order arrives.<br />
          <b>Predictive:</b> forecasts ready times and jointly matches couriers just in time to cut idle wait, food wait and delivery time.
        </p>
        <h3>Scenario</h3>
        <div className="row">
          {Object.keys(PRESETS).map((n) => <button key={n} onClick={() => apply({ ...p, ...PRESETS[n] })}>{n}</button>)}
        </div>
        {GROUPS.map(([group, sliders]) => (
          <div key={group}>
            <h3>{group}</h3>
            {sliders.map(([k, label, min, max, step]) => (
              <label key={k}>
                {label}: <b>{p[k]}</b>
                <input type="range" min={min} max={max} step={step} value={p[k]} onChange={(e) => setP({ ...p, [k]: Number(e.target.value) })} />
              </label>
            ))}
          </div>
        ))}
        <button className="primary" disabled={busy} onClick={() => run()}>{busy ? "Simulating…" : "Run simulation"}</button>
        <div className="row" style={{ marginTop: 8 }}>
          <button disabled={busy} onClick={() => apply({ ...p, seed: p.seed + 1 })}>New random scenario</button>
          <button disabled={busy || evBusy} onClick={runEvidence}>{evBusy ? `Testing ${EVIDENCE_RUNS} scenarios…` : `Test across ${EVIDENCE_RUNS} random scenarios`}</button>
        </div>
        {busy && <p className="muted">The first ever run downloads the Mansoura street map (one time, up to a minute).</p>}
        {err && <p className="err">{err}</p>}
      </aside>

      <section className="center">
        <div className="toggle">
          {Object.entries(NAMES).map(([v, label]) => (
            <button key={v} className={view === v ? `on ${v}` : ""} onClick={() => setView(v)}>{label}</button>
          ))}
        </div>
        <CityMap data={data} view={view} x={x} />
        <div className="player">
          <button disabled={!data} onClick={() => { if (x >= data.horizon) setX(0); setPlay(!play); }}>{play ? "Pause" : "Play"}</button>
          <input type="range" min={0} max={data ? data.horizon : 1} value={x} onChange={(e) => { setPlay(false); setX(Number(e.target.value)); }} />
          <span className="clock">{clock(x)}</span>
          <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} title="Simulation speed">
            {SPEEDS.map((s) => <option key={s} value={s}>{s === 1 ? "1× real time" : `${s}×`}</option>)}
          </select>
        </div>
        <div className="legend">
          {[["#16a34a", "idle courier"], ["#2563eb", "to restaurant"], ["#dc2626", "waiting at restaurant"], ["#7c3aed", "delivering"], ["#f59e0b", "restaurant (orders cooking)"], ["#dc2626", "overloaded kitchen"]].map(([c, t]) => (
            <span key={t}><i className="dot" style={{ background: c }} />{t}</span>
          ))}
        </div>
      </section>

      <aside className="panel">
        <h1>Results</h1>
        <p className="muted">{model && model.trained ? <>Predictor: <b>{model.info.model}</b> trained on DoorDash data. Held-out error <b>{model.info.test_mae_min} min</b> vs {model.info.baseline_mae_min} min for a constant guess (R² {model.info.test_r2}).</> : <>Predictor: <b>fallback</b> (no trained model found; see README, “Machine learning pipeline”).</>}</p>
        {!data ? <p className="muted">Run a simulation to see results.</p> : (
          <>
            <div className="headline">
              Predictive dispatch: average delivery time <b>{chg("avg_delivery")}</b>
              {data.algos.baseline.kpi.avg_driver_idle > 0 && <>, driver idle time <b>{chg("avg_driver_idle")}</b></>}
              {data.algos.baseline.kpi.avg_food_cold > 0 && <>, food waiting time <b>{chg("avg_food_cold")}</b></>}
              {" "}vs baseline.
            </div>
            <h3>Final results</h3>
            <table>
              <thead><tr><th></th><th>Baseline</th><th>Predictive</th></tr></thead>
              <tbody>
                {KPIS.map(([key, label, unit, low]) => {
                  const b = data.algos.baseline.kpi[key], q = data.algos.predictive.kpi[key];
                  return (
                    <tr key={key}>
                      <td>{label}{unit && ` (${unit})`}</td>
                      <td className={(low ? b < q : b > q) ? "win" : ""}>{b}</td>
                      <td className={(low ? q < b : q > b) ? "win" : ""}>{q}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <h3>Over time</h3>
            <Chart title="Orders delivered" series={series} field="n" x={x} T={data.horizon} />
            <Chart title="Driver idle minutes (cumulative)" series={series} field="idle" x={x} T={data.horizon} />
            <Chart title="Food-waiting minutes (cumulative)" series={series} field="cold" x={x} T={data.horizon} />
            <div className="legend" style={{ marginTop: 6 }}>
              {Object.entries(NAMES).map(([k, n]) => <span key={k}><i className="dot" style={{ background: COLOR[k] }} />{n}</span>)}
            </div>
            <h3>Live at {clock(x)}</h3>
            <table>
              <thead><tr><th></th><th>Baseline</th><th>Predictive</th></tr></thead>
              <tbody>
                {[["Delivered", "n"], ["Driver idle min", "idle"], ["Food waiting min", "cold"]].map(([label, f]) => (
                  <tr key={f}><td>{label}</td><td>{live.baseline[f].toFixed(f === "n" ? 0 : 1)}</td><td>{live.predictive[f].toFixed(f === "n" ? 0 : 1)}</td></tr>
                ))}
              </tbody>
            </table>
            <h3>Robustness (same settings, {EVIDENCE_RUNS} random scenarios)</h3>
            {!ev ? <p className="muted">Press “Test across {EVIDENCE_RUNS} random scenarios” to see how often predictive dispatch wins, including the runs where it does not.</p> : (
              <>
                <div className="headline">
                  Predictive dispatch improved average delivery time in <b>{ev.wins} of {ev.runs.length}</b> scenarios
                  (mean {ev.mean.delivery}%, worst {ev.min}%, best {ev.max}%). Driver idle time: mean {ev.mean.idle}% better.
                  Food waiting time: mean {ev.mean.food_cold}% better. Throughput: mean {ev.mean.throughput}% higher.
                </div>
                <table>
                  <thead><tr><th>Seed</th><th>Delivery</th><th>Idle</th><th>Food wait</th><th>Throughput</th></tr></thead>
                  <tbody>
                    {ev.runs.map((r) => (
                      <tr key={r.seed}><td>{r.seed}</td>
                        {["delivery", "idle", "food_cold", "throughput"].map((k) => <td key={k} className={r[k] < 0 ? "neg" : ""}>{r[k]}%</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="muted">Improvement vs baseline; positive = predictive better, red = predictive worse.</p>
              </>
            )}
          </>
        )}
      </aside>
    </main>
  );
}
