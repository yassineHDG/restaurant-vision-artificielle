"""Standalone dashboard demo with deterministic observations and temporary storage."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from config import PROJECT_ROOT
from database import connection
from database.repository import operations_history, sync_tables
from operations_config import OperationsSettings
from services.operations_service import OperationsService

FRONTEND = PROJECT_ROOT / "frontend"
SCENARIO = PROJECT_ROOT / "config" / "dashboard_demo.json"


class Demo:
    def __init__(self, directory: Path):
        self.directory = directory
        self.lock = Lock()
        self.scenario = json.loads(SCENARIO.read_text(encoding="utf-8"))
        self.settings = OperationsSettings()
        self.reset()

    def reset(self):
        connection.DATABASE_PATH = self.directory / "dashboard.db"
        connection.DATABASE_PATH.unlink(missing_ok=True)
        connection.init_database()
        self.tables = self.scenario["tables"]
        sync_tables([(table["id"], table["capacity"]) for table in self.tables])
        self.operations = OperationsService(self.tables, source="Simulation")
        self.operations.update_settings(self.settings)
        self.index = 0
        self.departed = set()
        self.disconnected = set()
        for table in sorted(self.tables, key=lambda item: item["occupied_since"]):
            self.operations.update_tables(
                [dict(table, occupancy_seconds=0)], table["occupied_since"]
            )
            self.operations.table_action(table["id"], "served")
        self.apply_step()

    def apply_step(self):
        step = self.scenario["steps"][self.index]
        now = step["seconds"]
        if departure := step.get("departure"):
            self.departed.add(departure)
        if disconnected := step.get("disconnect"):
            self.disconnected.add(disconnected)
        self.rows = [
            {
                "id": table["id"],
                "capacity": table["capacity"],
                "guests": 0 if table["id"] in self.departed else table["guests"],
                "occupancy_seconds": (
                    None if table["id"] in self.departed else now - table["occupied_since"]
                ),
            }
            for table in self.tables
        ]
        dwell = now - self.scenario["arrival_seconds"]
        group = self.scenario["group"] if dwell >= 0 else []
        tracks = [dict(track, dwell_seconds=dwell) for track in group]
        if passer := step.get("passer"):
            tracks.append(dict(track_id=passer, role="customer", queue_state="outside", dwell_seconds=0))
        entrance_state = "stale" if "entrance" in self.disconnected else "running"
        self.queue = {
            "state": entrance_state,
            "confirmed_queue_count": len(group),
            "confirmed_group_count": int(bool(group)),
            "average_wait_seconds": max(0, dwell),
            "max_wait_seconds": max(0, dwell),
            "tracks": tracks,
        }
        self.cameras = {
            "dining": {"label": "Salle", "state": "running", "active": True},
            "entrance": {"label": "Entrée", "state": entrance_state, "active": True},
        }
        self.operations.update_queue(self.queue, now)
        self.operations.update_tables(self.rows, now)

    def snapshot(self):
        operations = self.operations.live_status()
        occupied = sum(row["guests"] > 0 for row in self.rows)
        available = sum(table["state"] in {"free", "ready"} for table in operations["tables"].values())
        return {
            "step": {
                "number": self.index + 1,
                "total": len(self.scenario["steps"]),
                "label": self.scenario["steps"][self.index]["label"],
            },
            "status": {
                "state": "running",
                "source": "Simulation",
                "seated_guests": sum(row["guests"] for row in self.rows),
                "total_capacity": sum(row["capacity"] for row in self.rows),
                "total_tables": len(self.rows),
                "occupied_tables": occupied,
                "available_tables": available,
                "video_time_seconds": self.operations.last_video_time,
                "tables": self.rows,
                "cameras": self.cameras,
            },
            "queue": self.queue,
            "operations": dict(operations, cameras=self.cameras),
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    previous_database = connection.DATABASE_PATH
    with TemporaryDirectory(prefix="restaurant-dashboard-") as directory:
        try:
            app.state.demo = Demo(Path(directory))
            yield
        finally:
            connection.DATABASE_PATH = previous_database


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/", response_class=HTMLResponse)
def dashboard():
    page = (FRONTEND / "index.html").read_text(encoding="utf-8")
    return page.replace("<body>", '<body data-demo="true">', 1)


@app.get("/api/demo")
def snapshot():
    demo = app.state.demo
    with demo.lock:
        return demo.snapshot()


@app.post("/api/demo/{action}")
def change_step(action: str):
    demo = app.state.demo
    with demo.lock:
        if action == "reset":
            demo.reset()
        elif action == "next":
            if demo.index + 1 < len(demo.scenario["steps"]):
                demo.index += 1
                demo.apply_step()
        else:
            raise HTTPException(404, "Étape inconnue")
        return demo.snapshot()


@app.get("/api/operations/settings")
def get_settings():
    demo = app.state.demo
    with demo.lock:
        return demo.settings.model_dump()


@app.put("/api/operations/settings")
def set_settings(settings: OperationsSettings):
    demo = app.state.demo
    with demo.lock:
        demo.settings = settings
        demo.operations.update_settings(settings)
        demo.apply_step()
        return {"restart_required": False}


@app.post("/api/tables/{table_id}/actions/{action}")
def table_action(table_id: str, action: str):
    demo = app.state.demo
    with demo.lock:
        try:
            return {"table": demo.operations.table_action(table_id, action)}
        except KeyError as exc:
            raise HTTPException(404, "Table inconnue") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc


@app.post("/api/alerts/{alert_id}/acknowledge")
def acknowledge(alert_id: str):
    demo = app.state.demo
    with demo.lock:
        try:
            return {"alert": demo.operations.acknowledge_alert(alert_id)}
        except KeyError as exc:
            raise HTTPException(404, "Alerte inconnue ou déjà résolue") from exc


@app.get("/api/operations/history")
def history(hours: int = Query(24, ge=1, le=24 * 366)):
    with app.state.demo.lock:
        return operations_history(hours)
