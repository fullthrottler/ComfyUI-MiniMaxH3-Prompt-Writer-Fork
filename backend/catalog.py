from __future__ import annotations

import importlib.util
import json
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote

import folder_paths


CONFIG_PATH = Path(__file__).resolve().parents[1] / "models.json"


@lru_cache(maxsize=1)
def _configured_models() -> dict[str, dict[str, Any]]:
    try:
        configured = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {
        filename: item
        for item in configured
        for filename in item.get("files", [])
        if filename.lower().endswith(".gguf") and "mmproj" not in filename.lower()
    }


def model_setup_catalog() -> list[dict[str, Any]]:
    try:
        configured = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    result = []
    for item in configured:
        files = item.get("files", [])
        model_file = next((name for name in files if name.lower().endswith(".gguf") and "mmproj" not in name.lower()), None)
        projector_file = next((name for name in files if "mmproj" in name.lower()), None)
        repo = item.get("repo")
        revision = item.get("revision", "main")
        if not repo or not model_file or not projector_file:
            continue
        base = f"https://huggingface.co/{repo}"
        result.append({
            "id": item.get("id", model_file),
            "name": item.get("display_name", Path(model_file).stem),
            "vram_gb": item.get("vram_gb"),
            "recommended_context": item.get("recommended_context", "standard"),
            "model_file": model_file,
            "projector_file": projector_file,
            "repo_url": base,
            "source_label": f"Hugging Face · {repo}",
            "model_url": f"{base}/blob/{revision}/{quote(model_file)}",
            "projector_url": f"{base}/blob/{revision}/{quote(projector_file)}",
        })
    return result


import struct


def read_gguf_metadata(path: Path) -> dict[str, Any]:
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return {}
            header = f.read(20)
            if len(header) < 20:
                return {}
            version, n_tensors, n_kv = struct.unpack("<IQQ", header)

            def read_str() -> str:
                l_bytes = f.read(8)
                if len(l_bytes) < 8:
                    return ""
                length = struct.unpack("<Q", l_bytes)[0]
                return f.read(length).decode("utf-8", "replace")

            def read_val(vtype: int) -> Any:
                if vtype in (0, 1):
                    f.seek(1, 1)
                    return None
                elif vtype in (2, 3):
                    f.seek(2, 1)
                    return None
                elif vtype in (4, 5, 6):
                    f.seek(4, 1)
                    return None
                elif vtype == 7:
                    return struct.unpack("<?", f.read(1))[0]
                elif vtype == 8:
                    return read_str()
                elif vtype in (10, 11, 12):
                    f.seek(8, 1)
                    return None
                elif vtype == 9:
                    h = f.read(12)
                    if len(h) < 12:
                        return None
                    elem_type, arr_len = struct.unpack("<IQ", h)
                    if elem_type == 8:
                        return [read_str() for _ in range(arr_len)]
                    else:
                        elem_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                        size = elem_sizes.get(elem_type, 1)
                        f.seek(arr_len * size, 1)
                        return None
                else:
                    return None

            kv: dict[str, Any] = {}
            for _ in range(n_kv):
                k = read_str()
                vtype_bytes = f.read(4)
                if len(vtype_bytes) < 4:
                    break
                vtype = struct.unpack("<I", vtype_bytes)[0]
                val = read_val(vtype)
                if val is not None:
                    kv[k] = val
            return kv
    except Exception:
        return {}


def _detect_capabilities_and_arch(model_path: Path, projector: Path | None) -> tuple[dict[str, bool | None], str, bool]:
    name = model_path.stem
    normalized = name.lower().replace("_", "-")
    metadata = read_gguf_metadata(model_path)
    arch = str(metadata.get("general.architecture") or "").lower()
    chat_template = str(metadata.get("tokenizer.chat_template") or "")

    if not arch:
        if "gemma-4" in normalized or "gemma4" in normalized:
            arch = "gemma4"
        elif "gemma-3" in normalized or "gemma3" in normalized:
            arch = "gemma3"
        elif "qwen3.5" in normalized or "qwen35" in normalized or "qwen-3.5" in normalized:
            arch = "qwen35"
        elif "qwen3.6" in normalized or "qwen36" in normalized or "qwen-3.6" in normalized:
            arch = "qwen35"
        elif "qwen2.5-vl" in normalized or "qwen25-vl" in normalized:
            arch = "qwen25vl"
        elif "llava" in normalized:
            arch = "llava"
        else:
            arch = "unknown"

    vision_terms = ("image", "vision", "<|image_pad|>", "<image>", "pixel_values")
    has_vision_template = any(term in chat_template.lower() for term in vision_terms) if chat_template else False
    known_vision_arch = arch in (
        "gemma4",
        "gemma3",
        "qwen35",
        "qwen35moe",
        "qwen3vl",
        "qwen25vl",
        "qwen2vl",
        "llava",
        "minicpmv",
        "minicpm",
    )

    has_vision = bool(projector and (has_vision_template or known_vision_arch or "gemma-4" in normalized or "gemma4" in normalized))

    capabilities = {
        "images": True if has_vision else None,
        "video_frames": True if has_vision else None,
        "audio": False,
    }

    thinking = bool(
        "gemma-4" in normalized
        or "gemma4" in normalized
        or "reasoning" in normalized
        or "thinking" in normalized
        or "qwen" in normalized
        or "qwen3" in arch
    )

    return capabilities, arch, thinking


def _display_name(path: Path) -> str:
    return path.stem


def discover_models_with_diagnostics() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    scanned_roots: list[dict[str, Any]] = []

    search_roots: list[str] = []
    for folder_key in ("LLM", "llm_gguf", "llm"):
        try:
            paths = folder_paths.get_folder_paths(folder_key)
        except Exception:
            paths = []
        for path_str in paths:
            if path_str not in search_roots:
                search_roots.append(path_str)

    for root_name in search_roots:
        root = Path(root_name)
        root_diagnostics: dict[str, Any] = {
            "path": str(root),
            "exists": root.exists(),
            "model_files": [],
            "projector_files": [],
            "issues": [],
        }
        scanned_roots.append(root_diagnostics)
        if not root.exists():
            root_diagnostics["issues"].append("Directory does not exist.")
            continue

        gguf_files = [path for path in root.rglob("*.gguf") if "mmproj" not in path.name.lower()]
        projectors = [path for path in root.rglob("*.gguf") if "mmproj" in path.name.lower()]
        root_diagnostics["model_files"] = [str(path.resolve()) for path in sorted(gguf_files)]
        root_diagnostics["projector_files"] = [str(path.resolve()) for path in sorted(projectors)]
        if not gguf_files and not projectors:
            root_diagnostics["issues"].append("No GGUF model or mmproj files were found.")
        elif not gguf_files:
            root_diagnostics["issues"].append("Vision projector files were found, but no model GGUF was found.")
        for model_path in gguf_files:
            model_id = str(model_path.resolve())
            if model_id in seen:
                continue
            seen.add(model_id)
            name = _display_name(model_path)
            sibling_models = [p for p in gguf_files if p.parent == model_path.parent]
            sibling_projectors = [p for p in projectors if p.parent == model_path.parent]
            ambiguous_projector = len(sibling_models) > 1 or len(sibling_projectors) > 1
            projector = sibling_projectors[0] if len(sibling_models) == 1 and len(sibling_projectors) == 1 else None
            missing_dependencies = []
            setup_message = None
            if importlib.util.find_spec("llama_cpp") is None:
                missing_dependencies.append("llama-cpp-python")
            if ambiguous_projector:
                missing_dependencies.append("unambiguous mmproj GGUF")
                setup_message = "Multiple models or vision projectors share this folder. Keep each model and its matching projector in a separate subfolder."
                root_diagnostics["issues"].append(
                    f"{model_path.parent}: multiple model or mmproj files make pairing ambiguous."
                )
            elif projector is None:
                missing_dependencies.append("mmproj GGUF")
                root_diagnostics["issues"].append(
                    f"{model_path}: no mmproj GGUF was found in the same folder."
                )
            capabilities, arch, thinking = _detect_capabilities_and_arch(model_path, projector)
            configured = _configured_models().get(model_path.name, {})
            candidates.append(
                {
                    "id": model_id,
                    "name": name,
                    "family": "gguf",
                    "path": model_id,
                    "projector": str(projector.resolve()) if projector else None,
                    "format": "GGUF",
                    "architecture": arch,
                    "role": configured.get("role", "gguf-custom"),
                    "recommended_context": configured.get("recommended_context", "standard"),
                    "estimated_free_vram_mb": configured.get("estimated_free_vram_mb"),
                    "f16_kv_extra_mb_16k": configured.get("f16_kv_extra_mb_16k", 0),
                    "thinking": thinking,
                    "runtime_ready": not missing_dependencies,
                    "missing_dependencies": missing_dependencies,
                    "setup_message": setup_message,
                    "capabilities": capabilities,
                }
            )

    models = sorted(candidates, key=lambda item: item["name"].lower())
    diagnostics = {
        "roots": scanned_roots,
        "totals": {
            "models": len(models),
            "projectors": sum(len(root["projector_files"]) for root in scanned_roots),
            "ready_models": sum(1 for model in models if model["runtime_ready"]),
            "incomplete_models": sum(1 for model in models if not model["runtime_ready"]),
        },
    }
    return models, diagnostics


def discover_models() -> list[dict[str, Any]]:
    return discover_models_with_diagnostics()[0]


def find_model(model_id: str) -> dict[str, Any] | None:
    return next((model for model in discover_models() if model["id"] == model_id), None)
