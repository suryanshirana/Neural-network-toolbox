import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


"""
Unified server entrypoint.

Serves:
- Backend API (FastAPI) under `/api/*` (same routes as `backend/main.py`)
- Built frontend (Vite `frontend/dist`) under `/` with SPA fallback

Run:
  python main.py
or:
  uvicorn main:app --host 0.0.0.0 --port 8000

Dev (runs backend + Vite dev server together):
  python main.py --dev
"""


ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
FRONTEND_ASSETS_DIR = FRONTEND_DIST_DIR / "assets"


try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    # `.env` loading is optional; server still works without python-dotenv installed
    pass

# Ensure backend imports like `from routes import ...` work
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


app = FastAPI(
    title="Learn Neuro Box",
    description="Unified server for Learn Neuro Box (API + Frontend)",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)


# -------------------- CORS --------------------
cors_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

env_origins = os.getenv("ALLOWED_ORIGINS", "").split(",")
cors_origins.extend([origin.strip() for origin in env_origins if origin.strip()])
cors_origins = list(set(cors_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- API routes (unchanged) --------------------
from routes import (  # noqa: E402
    perceptron_router,
    gradient_router,
    loss_router,
    backprop_router,
    cnn_router,
    rnn_router,
    lstm_router,
    hopfield_router,
)

app.include_router(perceptron_router)
app.include_router(gradient_router)
app.include_router(loss_router)
app.include_router(backprop_router)
app.include_router(cnn_router)
app.include_router(rnn_router)
app.include_router(lstm_router)
app.include_router(hopfield_router)

try:
    from routes.smart_attendance_routes import router as smart_attendance_router  # noqa: E402

    # Smart attendance router uses prefix="/attendance" → we mount it under /api
    app.include_router(smart_attendance_router, prefix="/api")
except Exception:
    # Keep server booting even if optional deps are missing
    pass


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "Learn Neuro Box (unified)"}


# -------------------- Frontend static serving --------------------
if FRONTEND_ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_ASSETS_DIR)), name="assets")


def _frontend_index() -> FileResponse:
    index_path = FRONTEND_DIST_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Frontend build not found. Run `cd frontend && npm run build` to generate `frontend/dist`.",
        )
    return FileResponse(str(index_path))


@app.get("/")
def serve_frontend_root():
    return _frontend_index()


@app.get("/{full_path:path}")
def serve_frontend_spa(full_path: str):
    # Let FastAPI handle API routes normally
    if full_path.startswith("api"):
        raise HTTPException(status_code=404, detail="Not found")

    # If the requested file exists in dist (e.g. robots.txt), serve it
    candidate = (FRONTEND_DIST_DIR / full_path).resolve()
    try:
        candidate.relative_to(FRONTEND_DIST_DIR.resolve())
    except ValueError:
        # path traversal attempt
        raise HTTPException(status_code=400, detail="Invalid path")

    if candidate.is_file():
        return FileResponse(str(candidate))

    # SPA fallback (React Router)
    return _frontend_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learn Neuro Box (frontend + backend)")
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Run backend + Vite dev server simultaneously (recommended for development).",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--frontend-port", type=int, default=5173)
    args = parser.parse_args()

    if args.dev:
        # Start both processes:
        # - Backend: uvicorn main:app (this file)
        # - Frontend: Vite dev server
        backend_cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "main:app",
            "--reload",
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]

        # Ensure the frontend talks to the backend port when developing
        frontend_env = os.environ.copy()
        frontend_env.setdefault("VITE_API_URL", f"http://127.0.0.1:{args.port}/api")

        frontend_cmd = ["npm", "run", "dev", "--", "--host", args.host, "--port", str(args.frontend_port)]

        backend_proc = None
        frontend_proc = None
        try:
            backend_proc = subprocess.Popen(backend_cmd, cwd=str(ROOT_DIR))
            # Small delay so backend logs don't interleave too chaotically on startup
            time.sleep(0.4)
            frontend_proc = subprocess.Popen(frontend_cmd, cwd=str(ROOT_DIR / "frontend"), env=frontend_env)

            print(f"\n✓ Backend running:  http://127.0.0.1:{args.port}  (API: /api/*)")
            print(f"✓ Frontend running: http://127.0.0.1:{args.frontend_port}")
            print("Press Ctrl+C to stop both.\n")

            # Wait until one exits, then shut down the other
            while True:
                backend_code = backend_proc.poll() if backend_proc else 0
                frontend_code = frontend_proc.poll() if frontend_proc else 0
                if backend_code is not None or frontend_code is not None:
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            for proc in (frontend_proc, backend_proc):
                if proc and proc.poll() is None:
                    proc.terminate()
            # Give them a moment to exit, then kill if needed
            time.sleep(1.5)
            for proc in (frontend_proc, backend_proc):
                if proc and proc.poll() is None:
                    proc.kill()

        # Propagate failure if either process failed
        backend_rc = backend_proc.returncode if backend_proc else 0
        frontend_rc = frontend_proc.returncode if frontend_proc else 0
        sys.exit(backend_rc or frontend_rc or 0)

    # Production-style: serve built `frontend/dist` + API on the same port
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)

