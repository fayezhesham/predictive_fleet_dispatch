"""Real street network and real restaurants for the simulated city.

Data comes from OpenStreetMap through the Overpass API (free, no API key) and is cached in
data/city_cache.json, so the download happens once. Routing runs locally with Dijkstra on the real road
graph (one-way streets respected), which gives street-accurate paths and travel times without per-request API calls.
"""
import heapq, json, math, os, urllib.parse, urllib.request
from collections import deque

LAT, LNG = (float(v) for v in os.getenv("CITY_CENTER", "31.0409,31.3785").split(","))  # Mansoura, Egypt
RADIUS = int(os.getenv("CITY_RADIUS_M", "2500"))
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "city_cache.json")
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
KPH = {"motorway": 60, "trunk": 50, "primary": 40, "secondary": 35, "tertiary": 30,
       "unclassified": 25, "residential": 25, "living_street": 12}   # urban free-flow speeds by road class


def metres(a, b):
    """Approximate distance in metres between two (lat, lng) points."""
    return math.hypot((b[0] - a[0]) * 110540, (b[1] - a[1]) * 111320 * math.cos(math.radians(a[0])))


def _overpass(query):
    body = urllib.parse.urlencode({"data": query}).encode()
    last = None
    for url in OVERPASS:
        try:
            req = urllib.request.Request(url, body, {"User-Agent": "dispatch-demo/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # try the next mirror
            last = e
    raise RuntimeError(f"Overpass API unreachable ({last})")


def _download():
    around = f"(around:{RADIUS},{LAT},{LNG})"
    roads = _overpass('[out:json][timeout:90];(way["highway"~"^(%s)(_link)?$"]%s;>;);out body;' % ("|".join(KPH), around))
    pois = _overpass('[out:json][timeout:60];node["amenity"~"^(restaurant|fast_food)$"]["name"]%s;out body;' % around)
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in roads["elements"] if e["type"] == "node"}
    edges = []
    for w in (e for e in roads["elements"] if e["type"] == "way"):
        tags = w.get("tags", {})
        kph = KPH.get(tags.get("highway", "").replace("_link", ""), 25)
        refs = w["nodes"][::-1] if tags.get("oneway") == "-1" else w["nodes"]
        one = tags.get("oneway") in ("yes", "true", "1", "-1") or tags.get("junction") == "roundabout"
        for a, b in zip(refs, refs[1:]):
            if a in nodes and b in nodes:
                t = round(metres(nodes[a], nodes[b]) / (kph / 3.6), 2)
                edges.append([a, b, t])
                if not one:
                    edges.append([b, a, t])
    places = [{"name": e["tags"].get("name:en") or e["tags"]["name"], "lat": e["lat"], "lng": e["lon"]}
              for e in pois["elements"] if e["type"] == "node"]
    used = {n for a, b, _ in edges for n in (a, b)}
    data = {"nodes": {str(n): nodes[n] for n in used}, "edges": edges, "places": places}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w") as f:
        json.dump(data, f)
    return data


def dijkstra(graph, src):
    """Shortest travel times from src. Returns (dist, prev); prev lets us rebuild the street-by-street path."""
    dist, prev, heap = {src: 0.0}, {}, [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, t in graph.get(u, ()):
            if d + t < dist.get(v, 1e18):
                dist[v], prev[v] = d + t, u
                heapq.heappush(heap, (d + t, v))
    return dist, prev


def path(prev, node, src):
    """Nodes from `node` following prev back to `src`."""
    out = [node]
    while out[-1] != src:
        out.append(prev[out[-1]])
    return out


class City:
    def __init__(self):
        if os.path.exists(CACHE):
            with open(CACHE) as f:
                data = json.load(f)
        else:
            data = _download()
        xy = {int(k): tuple(v) for k, v in data["nodes"].items()}
        adj, radj = {}, {}
        for a, b, t in data["edges"]:
            adj.setdefault(a, []).append((b, t))
            radj.setdefault(b, []).append((a, t))
        hub = min(xy, key=lambda n: metres((LAT, LNG), xy[n]))
        core = self._reach(adj, hub) & self._reach(radj, hub)    # nodes mutually reachable by car
        self.xy = {n: xy[n] for n in core}
        self.nodes = sorted(core)                                # sorted => reproducible seeds
        self.adj = {a: [(b, t) for b, t in adj.get(a, []) if b in core] for a in core}
        self.radj = {a: [(b, t) for b, t in radj.get(a, []) if b in core] for a in core}
        self.places = []                                         # real restaurants within 120 m of a drivable road
        for pl in data["places"]:
            here = (pl["lat"], pl["lng"])
            n = min(self.nodes, key=lambda n: metres(here, self.xy[n]))
            if metres(here, self.xy[n]) < 120:
                self.places.append({**pl, "node": n})
        if len(self.places) < 3:
            raise RuntimeError("Too few restaurants found; try a larger CITY_RADIUS_M.")

    @staticmethod
    def _reach(graph, src):
        seen, q = {src}, deque([src])
        while q:
            for v, _ in graph.get(q.popleft(), ()):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen

    def ll(self, n):
        return [round(self.xy[n][0], 5), round(self.xy[n][1], 5)]
