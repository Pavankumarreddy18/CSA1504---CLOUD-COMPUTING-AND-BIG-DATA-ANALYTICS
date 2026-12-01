"""
Autonomous Route Recommendation Engine (Module 3).
1. Runs congestion-weighted Dijkstra's or A* over the 15-junction Bangalore road graph
   using live sensor telemetry across 6 corridors.
2. Snaps the selected waypoint sequence to REAL OpenStreetMap street geometry and
   turn-by-turn street instructions via OSRM (router.project-osrm.org) with caching
   and automatic offline fallback.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Tuple

import requests

NODES: Dict[str, Dict[str, Any]] = {
    "airport": {"name": "Kempegowda International Airport", "lat": 13.1979, "lng": 77.7063},
    "yelahanka": {"name": "Yelahanka New Town", "lat": 13.1007, "lng": 77.5963},
    "hebbal": {"name": "Hebbal Flyover", "lat": 13.0358, "lng": 77.5970},
    "mekhri": {"name": "Mekhri Circle", "lat": 13.0126, "lng": 77.5835},
    "majestic": {"name": "Majestic (Central Station)", "lat": 12.9772, "lng": 77.5713},
    "city_center": {"name": "City Center (MG Road)", "lat": 12.9719, "lng": 77.6085},
    "indiranagar": {"name": "Indiranagar 100ft Rd", "lat": 12.9784, "lng": 77.6408},
    "kr_puram": {"name": "KR Puram Hanging Bridge", "lat": 13.0012, "lng": 77.6950},
    "whitefield": {"name": "Whitefield (ITPL)", "lat": 12.9698, "lng": 77.7500},
    "marathahalli": {"name": "Marathahalli Bridge", "lat": 12.9591, "lng": 77.6974},
    "koramangala": {"name": "Koramangala Sony Signal", "lat": 12.9352, "lng": 77.6245},
    "hsr": {"name": "HSR Layout BDA", "lat": 12.9116, "lng": 77.6446},
    "silk_board": {"name": "Silk Board Junction", "lat": 12.9177, "lng": 77.6238},
    "jayanagar": {"name": "Jayanagar 4th Block", "lat": 12.9299, "lng": 77.5826},
    "electronic_city": {"name": "Electronic City Phase 1", "lat": 12.8458, "lng": 77.6705},
}

# (u, v, road_name, sensor_key, base_speed_kmh)
EDGES: List[Tuple[str, str, str, str, float]] = [
    ("airport", "yelahanka", "NH-44 Airport Expy", "nh44", 74.0),
    ("airport", "kr_puram", "Budigere Cross Bypass", "nh48", 64.0),
    ("yelahanka", "hebbal", "NH-44 Bellary Rd", "nh44", 62.0),
    ("hebbal", "mekhri", "Bellary Rd", "nh44", 48.0),
    ("hebbal", "kr_puram", "Outer Ring Rd (North)", "orr", 42.0),
    ("mekhri", "majestic", "Palace Rd", "mg", 34.0),
    ("mekhri", "city_center", "Queens Rd", "mg", 38.0),
    ("majestic", "city_center", "Kasturba Rd", "mg", 30.0),
    ("majestic", "jayanagar", "Lalbagh Rd", "mg", 34.0),
    ("city_center", "indiranagar", "MG Road – CMH Rd", "mg", 35.0),
    ("city_center", "koramangala", "Richmond – Hosur Rd", "hosur", 36.0),
    ("city_center", "jayanagar", "Richmond – JC Rd", "mg", 34.0),
    ("indiranagar", "kr_puram", "Old Madras Rd", "omr", 40.0),
    ("indiranagar", "marathahalli", "HAL Old Airport Rd", "orr", 36.0),
    ("indiranagar", "koramangala", "100ft Inner Ring Rd", "mg", 40.0),
    ("kr_puram", "whitefield", "ITPL Main Rd", "omr", 32.0),
    ("kr_puram", "marathahalli", "Outer Ring Rd (East)", "orr", 28.0),
    ("whitefield", "marathahalli", "Varthur – Marathahalli Rd", "orr", 30.0),
    ("marathahalli", "hsr", "Outer Ring Rd (Bellandur)", "orr", 25.0),
    ("marathahalli", "koramangala", "Wind Tunnel – Domlur Rd", "mg", 34.0),
    ("koramangala", "silk_board", "Hosur Rd", "hosur", 26.0),
    ("koramangala", "hsr", "Sarjapur – Agara Rd", "mg", 38.0),
    ("koramangala", "jayanagar", "Bannerghatta – Dairy Circle", "mg", 36.0),
    ("silk_board", "hsr", "ORR Silk Board Flyover", "orr", 24.0),
    ("silk_board", "jayanagar", "BTM Layout 16th Main", "nh48", 42.0),
    ("silk_board", "electronic_city", "Electronic City Elevated Expy", "hosur", 62.0),
    ("hsr", "electronic_city", "Hosur Service / Kudlu Rd", "hosur", 36.0),
]

_OSRM_CACHE: Dict[Tuple[str, ...], Dict[str, Any]] = {}


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


def _fetch_osrm_geometry(node_ids: List[str]) -> Optional[Dict[str, Any]]:
    """Snap a list of junction IDs to real OpenStreetMap streets using OSRM."""
    key = tuple(node_ids)
    if key in _OSRM_CACHE:
        return _OSRM_CACHE[key]
    if len(node_ids) < 2:
        return None

    coords_param = ";".join(f"{NODES[nid]['lng']},{NODES[nid]['lat']}" for nid in node_ids)
    url = (
        f"https://router.project-osrm.org/route/v1/driving/{coords_param}"
        "?overview=full&geometries=geojson&steps=true"
    )
    try:
        resp = requests.get(url, timeout=4.5)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        routes = payload.get("routes") or []
        if not routes:
            return None
        r0 = routes[0]
        # GeoJSON returns [lng, lat] -> convert to Leaflet [lat, lng]
        raw_coords = r0.get("geometry", {}).get("coordinates", [])
        latlngs = [[round(pt[1], 5), round(pt[0], 5)] for pt in raw_coords]
        distance_km = round(float(r0.get("distance", 0.0)) / 1000.0, 1)

        steps_clean: List[Dict[str, Any]] = []
        for leg in r0.get("legs", []):
            for st in leg.get("steps", []):
                maneuver = st.get("maneuver", {})
                mtype = maneuver.get("type", "continue")
                mod = maneuver.get("modifier", "")
                street = st.get("name") or "Local Road"
                dist_m = round(float(st.get("distance", 0.0)))
                if dist_m < 40 and mtype not in ("depart", "arrive"):
                    continue
                if mtype == "depart":
                    text = f"Start on {street}"
                elif mtype == "arrive":
                    text = "Arrive at destination"
                else:
                    turn = f"{mtype.replace('_', ' ').title()} {mod}".strip()
                    text = f"{turn} onto {street}"
                steps_clean.append(
                    {
                        "instruction": text,
                        "distance": f"{round(dist_m / 1000, 2)} km" if dist_m >= 1000 else f"{dist_m} m",
                    }
                )
        result = {
            "coordinates": latlngs,
            "distance_km": distance_km,
            "steps": steps_clean[:14],
            "street_snapped": True,
        }
        _OSRM_CACHE[key] = result
        return result
    except Exception:
        return None


def _build_adj(
    live_congestion: Dict[str, Dict[str, Any]],
    penalized_edges: Optional[Dict[Tuple[str, str], float]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    adj: Dict[str, List[Dict[str, Any]]] = {nid: [] for nid in NODES}
    penalized = penalized_edges or {}

    defaults = {"nh48": 38, "nh44": 34, "mg": 58, "omr": 54, "hosur": 64, "orr": 82}
    for u, v, road_name, sensor_key, base_speed in EDGES:
        n_u, n_v = NODES[u], NODES[v]
        dist_km = round(haversine_km(n_u["lat"], n_u["lng"], n_v["lat"], n_v["lng"]) * 1.24, 2)

        sensor = live_congestion.get(sensor_key, {})
        density = float(sensor.get("density", defaults.get(sensor_key, 55)))
        if density < 40:
            cong_lvl, mult = "low", 1.0
        elif density < 70:
            cong_lvl, mult = "medium", 1.75
        else:
            cong_lvl, mult = "high", 2.95

        base_time_min = (dist_km / base_speed) * 60.0
        travel_time_min = base_time_min * mult

        for a, b in ((u, v), (v, u)):
            extra_pen = penalized.get((a, b), 1.0)
            adj[a].append(
                {
                    "to": b,
                    "from": a,
                    "road_name": road_name,
                    "sensor_key": sensor_key,
                    "dist_km": dist_km,
                    "real_time_min": travel_time_min,
                    "search_cost": travel_time_min * extra_pen,
                    "congestion": cong_lvl,
                    "density": round(density, 1),
                }
            )
    return adj


def _shortest_path(
    adj: Dict[str, List[Dict[str, Any]]],
    source: str,
    target: str,
    algorithm: str = "dijkstra",
) -> Optional[Dict[str, Any]]:
    if source not in NODES or target not in NODES:
        return None
    if source == target:
        node = NODES[source]
        return {
            "nodes": [source],
            "node_names": [node["name"]],
            "roads": ["Already at destination"],
            "segments": [],
            "steps": [{"instruction": f"You are already at {node['name']}", "distance": "0 m"}],
            "coordinates": [[node["lat"], node["lng"]]],
            "distance_km": 0.0,
            "duration_min": 1,
            "congestion": "low",
            "street_snapped": False,
        }

    dst_lat, dst_lng = NODES[target]["lat"], NODES[target]["lng"]

    def heuristic(nid: str) -> float:
        if algorithm != "astar":
            return 0.0
        d = haversine_km(NODES[nid]["lat"], NODES[nid]["lng"], dst_lat, dst_lng)
        return (d / 75.0) * 60.0

    pq: List[Tuple[float, float, str, List[str], List[Dict[str, Any]]]] = [
        (heuristic(source), 0.0, source, [source], [])
    ]
    best_g: Dict[str, float] = {source: 0.0}

    while pq:
        _, g, u, path, edge_trace = heapq.heappop(pq)
        if u == target:
            total_dist = round(sum(e["dist_km"] for e in edge_trace), 1)
            real_mins = max(4, round(sum(e["real_time_min"] for e in edge_trace)))
            cong_scores = {"low": 1, "medium": 2, "high": 3}
            avg_c = sum(cong_scores[e["congestion"]] for e in edge_trace) / max(1, len(edge_trace))
            overall_cong = "low" if avg_c < 1.55 else ("medium" if avg_c < 2.25 else "high")

            roads_clean: List[str] = []
            segments_detail: List[Dict[str, Any]] = []
            for e in edge_trace:
                if not roads_clean or roads_clean[-1] != e["road_name"]:
                    roads_clean.append(e["road_name"])
                segments_detail.append(
                    {
                        "from": NODES[e["from"]]["name"].split(" (")[0],
                        "to": NODES[e["to"]]["name"].split(" (")[0],
                        "road": e["road_name"],
                        "distance_km": e["dist_km"],
                        "time_min": max(1, round(e["real_time_min"])),
                        "congestion": e["congestion"],
                        "density": e["density"],
                    }
                )

            return {
                "nodes": path,
                "node_names": [NODES[n]["name"] for n in path],
                "roads": roads_clean,
                "segments": segments_detail,
                "steps": [
                    {
                        "instruction": f"Head via {seg['road']} toward {seg['to']}",
                        "distance": f"{seg['distance_km']} km",
                    }
                    for seg in segments_detail
                ],
                "coordinates": [[NODES[n]["lat"], NODES[n]["lng"]] for n in path],
                "distance_km": total_dist,
                "duration_min": real_mins,
                "congestion": overall_cong,
                "street_snapped": False,
            }

        if g > best_g.get(u, float("inf")):
            continue

        for edge in adj[u]:
            v = edge["to"]
            new_g = g + edge["search_cost"]
            if new_g < best_g.get(v, float("inf")):
                best_g[v] = new_g
                f = new_g + heuristic(v)
                heapq.heappush(pq, (f, new_g, v, path + [v], edge_trace + [edge]))

    return None


def recommend_routes(
    source: str,
    target: str,
    algorithm: str = "dijkstra",
    live_congestion: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    live = live_congestion or {}
    penalized: Dict[Tuple[str, str], float] = {}
    routes: List[Dict[str, Any]] = []
    seen_paths = set()

    for _ in range(5):
        adj = _build_adj(live, penalized)
        res = _shortest_path(adj, source, target, algorithm=algorithm)
        if not res:
            break
        sig = tuple(res["nodes"])
        if sig not in seen_paths:
            seen_paths.add(sig)
            routes.append(res)
            if len(routes) == 3:
                break

        path = res["nodes"]
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            penalized[(u, v)] = penalized.get((u, v), 1.0) * 2.4
            penalized[(v, u)] = penalized.get((v, u), 1.0) * 2.4

    routes.sort(key=lambda r: r["duration_min"])

    # Snap top 3 routes to real OpenStreetMap road geometry via OSRM
    for rt in routes:
        osrm = _fetch_osrm_geometry(rt["nodes"])
        if osrm and osrm["coordinates"]:
            rt["coordinates"] = osrm["coordinates"]
            if osrm["distance_km"] > 0:
                rt["distance_km"] = osrm["distance_km"]
            if osrm["steps"]:
                rt["steps"] = osrm["steps"]
            rt["street_snapped"] = True

    if not routes:
        return {"routes": [], "time_saved_min": 0, "fuel_saved_liters": 0.0, "algorithm": algorithm}

    best, worst = routes[0], routes[-1]
    time_saved = max(0, worst["duration_min"] - best["duration_min"])
    best_fuel = best["distance_km"] * (0.075 if best["congestion"] == "low" else 0.095)
    worst_fuel = worst["distance_km"] * (0.115 if worst["congestion"] == "high" else 0.095)
    fuel_saved = round(max(0.2, worst_fuel - best_fuel + time_saved * 0.025), 1)

    return {
        "algorithm": algorithm,
        "source": source,
        "target": target,
        "routes": routes,
        "time_saved_min": time_saved,
        "fuel_saved_liters": fuel_saved,
    }


def get_map_segments(live_congestion: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    live = live_congestion or {}
    defaults = {"nh48": 38, "nh44": 34, "mg": 58, "omr": 54, "hosur": 64, "orr": 82}
    segments: List[Dict[str, Any]] = []
    for u, v, road_name, sensor_key, _ in EDGES:
        sensor = live.get(sensor_key, {})
        density = float(sensor.get("density", defaults.get(sensor_key, 55)))
        speed = float(sensor.get("speed", 42.0))
        count = int(sensor.get("count", 1400))
        level = "low" if density < 40 else ("medium" if density < 70 else "high")
        segments.append(
            {
                "name": road_name,
                "sensor_key": sensor_key,
                "coords": [[NODES[u]["lat"], NODES[u]["lng"]], [NODES[v]["lat"], NODES[v]["lng"]]],
                "level": level,
                "density": round(density, 1),
                "speed": round(speed, 1),
                "count": count,
            }
        )
    return segments
