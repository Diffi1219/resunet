import os
from typing import Dict, List, Optional

from osgeo import gdal


def _list_image_files(image_dir: str) -> List[str]:
    if not os.path.isdir(image_dir):
        return []
    files = []
    for name in sorted(os.listdir(image_dir)):
        full = os.path.join(image_dir, name)
        if os.path.isfile(full) and name.lower().endswith((".tif", ".tiff")):
            files.append(full)
    return files


def detect_channel_order(image_path: str) -> Dict[str, object]:
    ds = gdal.Open(image_path)
    if ds is None:
        return {"status": "error", "message": f"Cannot open image: {image_path}"}

    raster_count = ds.RasterCount
    interps = []
    for idx in range(1, raster_count + 1):
        interp = ds.GetRasterBand(idx).GetColorInterpretation()
        interps.append(gdal.GetColorInterpretationName(interp))

    ds = None

    order = "unknown"
    if raster_count >= 3:
        first_three = [i.lower() for i in interps[:3]]
        if first_three == ["red", "green", "blue"]:
            order = "rgb"
        elif first_three == ["blue", "green", "red"]:
            order = "bgr"

    return {
        "status": "ok",
        "image_path": image_path,
        "raster_count": raster_count,
        "color_interpretations": interps,
        "detected_order": order,
    }


def inspect_training_channel_order(image_dir: str) -> Dict[str, object]:
    images = _list_image_files(image_dir)
    if not images:
        return {
            "status": "error",
            "message": f"No tif/tiff files found in: {image_dir}",
        }
    return detect_channel_order(images[0])


def resolve_channel_order(config_value: str, detected_order: Optional[str]) -> str:
    if config_value in {"rgb", "bgr"}:
        return config_value
    if detected_order in {"rgb", "bgr"}:
        return detected_order
    return "rgb"
