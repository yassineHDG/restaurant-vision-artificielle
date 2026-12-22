"""Dynamic queue limit: how many people the queue can hold right now.

Business case (hand-over, page 1): between noon and 2 pm the owner wants a queue
limit that follows the room. "If two tables of four should be ready soon, eight
seats are a reference, subject to group sizes and cleaning time."

For every table we estimate when it can take a new group:
  free / ready     -> now
  needs_cleaning   -> remaining cleaning time
  occupied         -> predicted release + cleaning time
Tables available within the horizon give the limit in seats. The waiting groups
(oldest first) are then placed on those tables, each group on the smallest table
that fits it, to tell how many of the people already queuing will be seated
within the horizon and how many should be warned of a longer wait.
"""

from __future__ import annotations


def table_available_in(table: dict, cleaning_seconds: float) -> float | None:
    """Seconds until the table can take a new group, None when unknown."""
    state = table.get("state")
    if state in ("free", "ready"):
        return 0.0
    if state == "needs_cleaning":
        elapsed = float(table.get("cleaning_elapsed_seconds") or 0.0)
        return max(0.0, cleaning_seconds - elapsed)
    if state == "occupied":
        release = table.get("predicted_release_seconds")
        if release is None:
            return None
        return float(release) + cleaning_seconds
    return None


def compute_queue_limit(
    tables: list[dict],
    waiting_groups: list[dict],
    horizon_seconds: float,
    cleaning_seconds: float,
) -> dict:
    """tables: {id, capacity, state, predicted_release_seconds, cleaning_elapsed_seconds}
    waiting_groups: {group_id, party_size, dwell_seconds} (any order)."""
    upcoming = []
    for table in tables:
        capacity = int(table.get("capacity") or 0)
        when = table_available_in(table, cleaning_seconds)
        if capacity <= 0 or when is None:
            continue
        upcoming.append({"id": table["id"], "capacity": capacity,
                         "available_in_seconds": round(when, 1),
                         "within_horizon": when <= horizon_seconds})
    upcoming.sort(key=lambda item: (item["available_in_seconds"], item["capacity"]))
    soon = [item for item in upcoming if item["within_horizon"]]
    limit_people = sum(item["capacity"] for item in soon)

    groups = sorted(
        ({"group_id": g.get("group_id"), "party_size": max(1, int(g.get("party_size") or 1)),
          "dwell_seconds": float(g.get("dwell_seconds") or 0.0)} for g in waiting_groups),
        key=lambda g: -g["dwell_seconds"],  # oldest first
    )
    free_tables = [dict(item) for item in soon]
    placements, unplaced = [], []
    for group in groups:
        fits = [t for t in free_tables if t["capacity"] >= group["party_size"]]
        if not fits:
            unplaced.append(group)
            continue
        table = min(fits, key=lambda t: (t["capacity"], t["available_in_seconds"]))
        free_tables.remove(table)
        placements.append({**group, "table_id": table["id"],
                           "seat_in_seconds": table["available_in_seconds"]})
    queue_people = sum(g["party_size"] for g in groups)
    seatable_people = sum(p["party_size"] for p in placements)
    over_people = queue_people - seatable_people
    too_big = [g for g in unplaced if g["party_size"] > max((t["capacity"] for t in upcoming), default=0)]

    room_left = sum(t["capacity"] for t in free_tables) if over_people <= 0 else 0
    horizon_minutes = round(horizon_seconds / 60)
    if not upcoming:
        message = "Aucune table configurée : limite indisponible."
    elif limit_people == 0:
        message = f"Aucune table libre dans les {horizon_minutes} prochaines minutes."
    elif over_people > 0:
        message = (f"{over_people} personne(s) de la file ne seront pas placées dans les "
                   f"{horizon_minutes} min : les prévenir d'une attente plus longue.")
    else:
        message = (f"{limit_people} places prêtes dans les {horizon_minutes} min : "
                   f"la file peut encore accueillir {room_left} personne(s).")
    return {
        "limit_people": limit_people,
        "horizon_minutes": horizon_minutes,
        "cleaning_minutes": round(cleaning_seconds / 60, 1),
        "queue_people": queue_people,
        "seatable_people": seatable_people,
        "over_limit_people": max(0, over_people),
        "room_left_people": room_left,
        "tables_soon": soon,
        "placements": placements,
        "groups_too_big": [g["group_id"] for g in too_big],
        "message": message,
    }
