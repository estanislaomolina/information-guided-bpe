"""Inventario de recursos y límite temporal explícito para preparar #13.

No entrena, reserva GPU ni descarga datos. Espacio libre del filesystem no
equivale a cuota asignada; GPUs visibles no equivalen a slots autorizados.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess


def execution_budget(max_seconds: float, now: datetime, *, stop_at: datetime | None = None,
                     margin_seconds: float = 300) -> float:
    """Presupuesto de pared, opcionalmente acotado por mantenimiento explícito.

    Las fechas requieren zona horaria. No se infiere un cierre diario de las
    07:00; el mantenimiento es un dato que aporta el operador. Este presupuesto
    no fija exposición, FLOPs ni horas-GPU científicas del experimento.
    """
    if (isinstance(max_seconds, bool) or not math.isfinite(max_seconds) or max_seconds <= 0
            or isinstance(margin_seconds, bool) or not math.isfinite(margin_seconds) or margin_seconds < 0):
        raise ValueError("Presupuesto positivo y margen no negativo, ambos finitos")
    if now.utcoffset() is None or (stop_at is not None and stop_at.utcoffset() is None):
        raise ValueError("Las fechas requieren zona horaria explícita")
    budget = float(max_seconds)
    if stop_at is not None:
        budget = min(budget, (stop_at - now).total_seconds() - margin_seconds)
    if budget <= 0:
        raise ValueError("No queda tiempo antes del mantenimiento con el margen indicado")
    return budget


def _memory() -> dict:
    """Bytes de RAM del host Linux; disponible no significa reservado."""
    path = Path("/proc/meminfo")
    if not path.exists():
        return {"total_bytes": None, "available_bytes": None, "source": "unavailable"}
    values = {}
    for line in path.read_text().splitlines():
        name, value = line.split(":", 1)
        if name in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            values[name] = int(value.split()[0]) * 1024
    return {"total_bytes": values.get("MemTotal"), "available_bytes": values.get("MemAvailable"),
            "swap_total_bytes": values.get("SwapTotal"), "swap_free_bytes": values.get("SwapFree"),
            "source": "proc_meminfo"}


def _nvidia() -> dict:
    """Consultar todas las GPU físicas sin modificar ni matar procesos."""
    if shutil.which("nvidia-smi") is None:
        return {"status": "unavailable", "devices": [], "reason": "nvidia-smi no está en PATH"}
    fields = ("index", "uuid", "name", "memory.total", "memory.free", "utilization.gpu", "driver_version")
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                                 "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=15, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "error", "devices": [], "reason": str(error)}
    devices = []
    for raw in csv.reader(result.stdout.splitlines()):
        if not raw:
            continue
        if len(raw) != len(fields):
            raise ValueError("Respuesta de nvidia-smi incompatible con el inventario")
        row = dict(zip(fields, (value.strip() for value in raw)))
        # Conservar valores no numéricos como desconocidos, nunca como cero.
        def number(key):
            try:
                value = float(row[key])
                return value if math.isfinite(value) else None
            except ValueError:
                return None
        devices.append({"index": row["index"], "uuid": row["uuid"], "name": row["name"],
                        "total_bytes": int(number("memory.total") * 2**20) if number("memory.total") is not None else None,
                        "free_bytes": int(number("memory.free") * 2**20) if number("memory.free") is not None else None,
                        "utilization_percent": number("utilization.gpu"), "driver": row["driver_version"]})
    return {"status": "observed", "devices": devices}


def _torch() -> dict:
    """Detectar el entorno Python actual, sin instanciar modelo ni tensor CUDA."""
    try:
        import torch
    except ImportError as error:
        return {"status": "unavailable", "reason": str(error)}
    try:
        available = torch.cuda.is_available()
        devices = [{"logical_index": i, "name": torch.cuda.get_device_name(i),
                    "total_bytes": torch.cuda.get_device_properties(i).total_memory}
                   for i in range(torch.cuda.device_count())] if available else []
        return {"status": "observed", "version": str(torch.__version__),
                "compiled_cuda": torch.version.cuda, "cuda_available": available, "devices": devices}
    except Exception as error:
        return {"status": "error", "version": str(torch.__version__), "reason": str(error)}


def inventory(storage_paths) -> dict:
    """Fotografía de un host y rutas existentes; repetir por máquina/entorno.

    Las rutas se resuelven para identificar symlinks y filesystem. No se suman
    sus espacios: dos rutas pueden pertenecer al mismo disco. No certifica
    cuotas, persistencia, mantenimiento ni autorización para ocupar GPU.
    """
    storage = []
    for value in storage_paths:
        path = Path(value).resolve(strict=True)
        usage = shutil.disk_usage(path)
        storage.append({"path": str(path), "filesystem_device": path.stat().st_dev,
                        "total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free,
                        "writable_by_current_user": os.access(path, os.W_OK),
                        "quota_bytes": None, "persistence_confirmed": None})
    return {"format": "scale_resource_inventory_v1", "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "hostname": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
            "cpu_logical_count": os.cpu_count(), "memory": _memory(), "storage": storage,
            "nvidia": _nvidia(), "torch": _torch(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "approved_gpu_slots": None, "max_gpu_hours": None, "maintenance": None,
            "scope": "Fotografía sin entrenamiento; visibilidad/disponibilidad no implica asignación ni presupuesto."}
