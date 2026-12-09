"""Download and cache the street network and restaurants once:  python prefetch.py"""
from city import City

c = City()
print(f"OK: {len(c.nodes)} road nodes, {len(c.places)} restaurants cached.")
