"""A fictional, reproducible urban bus network (not live Delhi transit data)."""
STATIONS = {
    "North Gate": (0.11, 0.21), "University": (0.38, 0.14),
    "Tech Park": (0.72, 0.20), "Central": (0.39, 0.50),
    "Market": (0.12, 0.70), "Museum": (0.69, 0.53),
    "Riverside": (0.40, 0.85), "Airport": (0.89, 0.82),
}
# start, end, kilometres, scheduled minutes, bus priority
LINKS = [
    ("North Gate", "University", 3.1, 11, 1),
    ("North Gate", "Market", 4.0, 14, 0),
    ("North Gate", "Central", 5.2, 17, 0),
    ("University", "Central", 2.4, 9, 1),
    ("University", "Tech Park", 4.1, 13, 0),
    ("Central", "Tech Park", 4.5, 15, 0),
    ("Central", "Museum", 3.2, 10, 1),
    ("Central", "Market", 2.8, 10, 0),
    ("Market", "Riverside", 3.2, 11, 1),
    ("Central", "Riverside", 3.7, 12, 0),
    ("Riverside", "Museum", 3.1, 11, 1),
    ("Museum", "Tech Park", 2.6, 9, 1),
    ("Museum", "Airport", 4.9, 16, 0),
    ("Riverside", "Airport", 5.8, 18, 1),
    ("Tech Park", "Airport", 6.0, 20, 0),
]
EDGES = {}
for a,b,km,minutes,priority in LINKS:
    for u,v in [(a,b),(b,a)]:
        EDGES[(u,v)] = {"edge_id": f"{u}|{v}", "km":km,
                       "scheduled_min":minutes, "priority":priority}
SCENARIOS = {
    "Morning commute": {"hour":8,"weekday":1,"rain":0.2,"traffic":0.65,"event":0},
    "Heavy rain": {"hour":18,"weekday":4,"rain":0.92,"traffic":0.77,"event":0},
    "Clear weekend": {"hour":12,"weekday":6,"rain":0.0,"traffic":0.24,"event":0},
    "Stadium event": {"hour":19,"weekday":5,"rain":0.1,"traffic":0.84,"event":1},
    "Late evening": {"hour":22,"weekday":2,"rain":0.0,"traffic":0.18,"event":0},
}
FEATURES = ["km","scheduled_min","priority","hour","weekday","rain","traffic","event"]
