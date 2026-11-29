import os
import argparse
import json
import random
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import sys

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    base = sys._MEIPASS
    os.environ.setdefault("GDAL_DATA", os.path.join(base, "osgeo", "data"))
    os.environ.setdefault("PROJ_LIB", os.path.join(base, "osgeo", "proj"))

import numpy as np
from osgeo import gdal, ogr

try:
    from src.config_io import load_yaml_config
except ModuleNotFoundError:  # Allow running as: python src/reprocess.py
    from config_io import load_yaml_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(BASE_DIR, os.pardir))


def _abs_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    # Legacy support: "../data" was historically relative to src/.
    if path == ".." or path.startswith(f"..{os.sep}"):
        return os.path.normpath(os.path.join(BASE_DIR, path))
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


# ==================== 全局配置 ====================
# 数据根目录，程序会遍历该目录下的所有子目录（如 E49Mosaic, E50Mosaic）
DATA_ROOT = "../data"         ###########################################

# 每个子目录中影像切片所在目录名（兼容常见拼写）
RECLIP_DIR_CANDIDATES = ("ReCliped", "ReClipped", "recliped", "reclipped")   ###########################################

# 可选：影像索引 shp（用于先做“影像 shp 与标签 shp”配对）
# 如果为 None，程序会自动收集 case 目录下所有影像 shp（常见为与 tif 同名）。
IMAGE_SHP_NAME: Optional[str] = None
IMAGE_SHP_SEARCH_ROOTS: Sequence[str] = ()

# 标签 shp（手工标注）
# 文件名不固定时请保持为 None，程序会在检索根目录递归查找所有 .shp。
LABEL_SHP_NAME: Optional[str] = None
# 标签 shp 外部检索根目录（可放多个目录）
LABEL_SHP_SEARCH_ROOTS: Sequence[str] = ("../data/guangfu",)   ##########################################

# 数据集输出路径（直接输出到该目录，不再保留 processed 中间结果）
OUTPUT_DATASET_DIR = "../data/dataset"

# COCO 输出布局
COCO_IMAGES_DIRNAME = "images"
COCO_ANNOTATIONS_DIRNAME = "annotations"

# COCO 类别定义（顺序即 category_id）
COCO_CATEGORIES = [
    {"id": 1, "name": "光伏板", "supercategory": "object"},
]

# 是否保留二值 mask 切片（仅在 COCO 输出之外需要）
SAVE_MASK_TIFS = False

# 切片配置
PATCH_SIZE = 512
OVERLAP = 0
BACKGROUND_KEEP_RATIO = 0.00  # 纯背景切片保留比例

# 并发配置
MAX_WORKERS = 2 #max(1, (os.cpu_count() or 4) // 4)
#MAX_WORKERS = 16
RANDOM_SEED = 42

# 数据集划分
TRAIN_RATIO = 0.7
TEST_RATIO = 0.2
VAL_RATIO = 0.1

# 为 True 时，运行前清空 dataset 输出目录
CLEAN_OUTPUT_DIRS = False
# 打印线程池线程名（用于确认 MAX_WORKERS 生效）
DEBUG_THREADS = True

_THREAD_NAMES: set = set()
_THREAD_NAMES_LOCK = threading.Lock()
# ================================================


def _get_coco_annotation_paths(dataset_dir: str) -> Dict[str, str]:
    dataset_dir = _abs_path(dataset_dir)
    ann_dir = os.path.join(dataset_dir, COCO_ANNOTATIONS_DIRNAME)
    return {
        "train": os.path.join(ann_dir, "instances_train.json"),
        "test": os.path.join(ann_dir, "instances_test.json"),
        "val": os.path.join(ann_dir, "instances_val.json"),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="遥感切片预处理")
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config path (uses reprocess section)",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="输入数据根目录（可相对 src/reprocess.py）",
    )
    parser.add_argument(
        "--output-dataset-dir",
        default=None,
        help="预处理后数据集输出目录（可相对 src/reprocess.py）",
    )
    parser.add_argument(
        "--label-shp-root",
        dest="label_shp_roots",
        action="append",
        default=None,
        help="标签 shp 根目录，可多次传入，例如: --label-shp-root ../data/guangfu",
    )
    parser.add_argument(
        "--label-shp-search-roots",
        dest="label_shp_roots",
        action="append",
        default=None,
        help="标签 shp 根目录（别名），可多次传入，例如: --label-shp-search-roots ../data/guangfu",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="线程池大小（降低可减少内存占用）",
    )
    parser.add_argument(
        "--clean-output-dirs",
        dest="clean_output_dirs",
        action="store_true",
        help="运行前清空输出目录",
    )
    parser.add_argument(
        "--no-clean-output-dirs",
        dest="clean_output_dirs",
        action="store_false",
        help="运行前不清空输出目录（便于续跑）",
    )
    parser.add_argument(
        "--debug-threads",
        dest="debug_threads",
        action="store_true",
        help="打印线程池线程名（用于确认 MAX_WORKERS 生效）",
    )
    parser.set_defaults(clean_output_dirs=None)
    return parser


def _apply_runtime_overrides(args: argparse.Namespace) -> None:
    global DATA_ROOT, OUTPUT_DATASET_DIR, LABEL_SHP_SEARCH_ROOTS, CLEAN_OUTPUT_DIRS, DEBUG_THREADS, MAX_WORKERS

    if args.data_root:
        DATA_ROOT = args.data_root
    if args.output_dataset_dir:
        OUTPUT_DATASET_DIR = args.output_dataset_dir

    if args.label_shp_roots:
        LABEL_SHP_SEARCH_ROOTS = tuple(args.label_shp_roots)

    if args.max_workers is not None:
        MAX_WORKERS = max(1, int(args.max_workers))

    if args.clean_output_dirs is not None:
        CLEAN_OUTPUT_DIRS = bool(args.clean_output_dirs)
    if getattr(args, "debug_threads", False):
        DEBUG_THREADS = True


def _apply_config_overrides(cfg: Dict[str, object]) -> None:
    global DATA_ROOT
    global OUTPUT_DATASET_DIR
    global LABEL_SHP_SEARCH_ROOTS
    global IMAGE_SHP_NAME
    global LABEL_SHP_NAME
    global RECLIP_DIR_CANDIDATES
    global PATCH_SIZE
    global OVERLAP
    global BACKGROUND_KEEP_RATIO
    global MAX_WORKERS
    global RANDOM_SEED
    global TRAIN_RATIO
    global TEST_RATIO
    global VAL_RATIO
    global CLEAN_OUTPUT_DIRS
    global DEBUG_THREADS

    if not isinstance(cfg, dict):
        return

    if cfg.get("data_root"):
        DATA_ROOT = str(cfg["data_root"])
    if cfg.get("output_dataset_dir"):
        OUTPUT_DATASET_DIR = str(cfg["output_dataset_dir"])

    if cfg.get("label_shp_roots") is not None:
        LABEL_SHP_SEARCH_ROOTS = tuple(cfg["label_shp_roots"])

    if cfg.get("image_shp_name") is not None:
        IMAGE_SHP_NAME = cfg["image_shp_name"]
    if cfg.get("label_shp_name") is not None:
        LABEL_SHP_NAME = cfg["label_shp_name"]

    if cfg.get("reclip_dir_candidates") is not None:
        RECLIP_DIR_CANDIDATES = tuple(cfg["reclip_dir_candidates"])

    if cfg.get("patch_size") is not None:
        PATCH_SIZE = int(cfg["patch_size"])
    if cfg.get("overlap") is not None:
        OVERLAP = int(cfg["overlap"])
    if cfg.get("background_keep_ratio") is not None:
        BACKGROUND_KEEP_RATIO = float(cfg["background_keep_ratio"])

    if cfg.get("max_workers") is not None:
        MAX_WORKERS = max(1, int(cfg["max_workers"]))
    if cfg.get("random_seed") is not None:
        RANDOM_SEED = int(cfg["random_seed"])

    if cfg.get("train_ratio") is not None:
        TRAIN_RATIO = float(cfg["train_ratio"])
    if cfg.get("test_ratio") is not None:
        TEST_RATIO = float(cfg["test_ratio"])
    if cfg.get("val_ratio") is not None:
        VAL_RATIO = float(cfg["val_ratio"])

    if cfg.get("clean_output_dirs") is not None:
        CLEAN_OUTPUT_DIRS = bool(cfg["clean_output_dirs"])
    if cfg.get("debug_threads") is not None:
        DEBUG_THREADS = bool(cfg["debug_threads"])


@dataclass
class ProcessingTask:
    case_name: str
    tif_path: str
    label_shp_paths: Tuple[str, ...]


def _safe_name(text: str) -> str:
    result = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_"):
            result.append(ch)
        else:
            result.append("_")
    return "".join(result).strip("_") or "unknown"


def _build_bbox_polygon(gt: Tuple[float, float, float, float, float, float], width: int, height: int):
    corners = [
        gdal.ApplyGeoTransform(gt, 0, 0),
        gdal.ApplyGeoTransform(gt, width, 0),
        gdal.ApplyGeoTransform(gt, width, height),
        gdal.ApplyGeoTransform(gt, 0, height),
    ]
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in corners:
        ring.AddPoint(x, y)
    ring.AddPoint(corners[0][0], corners[0][1])

    polygon = ogr.Geometry(ogr.wkbPolygon)
    polygon.AddGeometry(ring)
    return polygon


def _invert_geotransform(gt: Tuple[float, float, float, float, float, float]) -> Tuple[bool, Tuple[float, float, float, float, float, float]]:
    result = gdal.InvGeoTransform(gt)
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], (int, bool)):
        return bool(result[0]), result[1]
    if isinstance(result, tuple) and len(result) == 6:
        return True, result
    return False, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _geom_to_coco_segments(geom: ogr.Geometry, inv_gt, x_offset: int, y_offset: int) -> List[List[float]]:
    segments: List[List[float]] = []

    def _ring_to_segment(ring: ogr.Geometry) -> Optional[List[float]]:
        if ring is None:
            return None
        pts: List[float] = []
        for i in range(ring.GetPointCount()):
            x_world, y_world, _ = ring.GetPoint(i)
            px, py = gdal.ApplyGeoTransform(inv_gt, x_world, y_world)
            px -= x_offset
            py -= y_offset
            pts.extend([float(px), float(py)])
        if len(pts) < 6:
            return None
        return pts

    def _handle_polygon(poly: ogr.Geometry) -> None:
        ring = poly.GetGeometryRef(0)
        seg = _ring_to_segment(ring)
        if seg:
            segments.append(seg)

    if geom.GetGeometryType() == ogr.wkbPolygon or geom.GetGeometryType() == ogr.wkbPolygon25D:
        _handle_polygon(geom)
    elif geom.GetGeometryType() in (ogr.wkbMultiPolygon, ogr.wkbMultiPolygon25D):
        for i in range(geom.GetGeometryCount()):
            _handle_polygon(geom.GetGeometryRef(i))

    return segments


def _segments_to_bbox_and_area(segments: List[List[float]]) -> Tuple[List[float], float]:
    xs: List[float] = []
    ys: List[float] = []
    area = 0.0

    for seg in segments:
        pts = list(zip(seg[0::2], seg[1::2]))
        xs.extend([p[0] for p in pts])
        ys.extend([p[1] for p in pts])
        if len(pts) >= 3:
            poly_area = 0.0
            for i in range(len(pts)):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % len(pts)]
                poly_area += x1 * y2 - x2 * y1
            area += abs(poly_area) * 0.5

    if not xs or not ys:
        return [0.0, 0.0, 0.0, 0.0], 0.0

    min_x = min(xs)
    min_y = min(ys)
    max_x = max(xs)
    max_y = max(ys)
    return [float(min_x), float(min_y), float(max_x - min_x), float(max_y - min_y)], float(area)


def _load_coco_json(path: str) -> Dict[str, object]:
    if not os.path.isfile(path):
        return {"images": [], "annotations": [], "categories": COCO_CATEGORIES}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {"images": [], "annotations": [], "categories": COCO_CATEGORIES}

    images = data.get("images") or []
    annotations = data.get("annotations") or []
    categories = data.get("categories") or COCO_CATEGORIES
    return {"images": images, "annotations": annotations, "categories": categories}


def _save_coco_json(path: str, data: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def _manifest_path(dataset_dir: str) -> str:
    dataset_dir = _abs_path(dataset_dir)
    return os.path.join(dataset_dir, ".reprocess_manifest.json")


def _build_manifest_meta() -> Dict[str, object]:
    return {
        "data_root": _abs_path(DATA_ROOT),
        "output_dataset_dir": _abs_path(OUTPUT_DATASET_DIR),
        "patch_size": PATCH_SIZE,
        "overlap": OVERLAP,
        "background_keep_ratio": BACKGROUND_KEEP_RATIO,
        "train_ratio": TRAIN_RATIO,
        "test_ratio": TEST_RATIO,
        "val_ratio": VAL_RATIO,
        "random_seed": RANDOM_SEED,
    }


def _load_manifest(path: str, expected_meta: Dict[str, object]) -> Tuple[Dict[str, object], set, set, bool]:
    if not os.path.isfile(path):
        return {"version": 1, "meta": expected_meta, "completed": [], "failed": []}, set(), set(), True

    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[警告] 读取清单失败，将忽略并重建: {exc}")
        return {"version": 1, "meta": expected_meta, "completed": [], "failed": []}, set(), set(), False

    meta = data.get("meta", {})
    if meta != expected_meta:
        print("[警告] 清单参数不一致，将忽略清单并不做半跑清理，建议删除清单或清空输出目录。")
        return {"version": 1, "meta": expected_meta, "completed": [], "failed": []}, set(), set(), False

    completed = data.get("completed", [])
    failed = data.get("failed", [])
    return {
        "version": 1,
        "meta": expected_meta,
        "completed": list(completed),
        "failed": list(failed),
    }, set(completed), set(failed), True


def _save_manifest(path: str, data: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def _cleanup_partial_outputs(
    split_dirs: Dict[str, Tuple[str, Optional[str]]],
    case_name: str,
    tif_path: str,
) -> None:
    safe_case = _safe_name(case_name)
    safe_tif = _safe_name(os.path.splitext(os.path.basename(tif_path))[0])
    prefix = f"{safe_case}_{safe_tif}_"
    removed = 0

    for split_name, (img_dir, label_dir) in split_dirs.items():
        targets = [("image", img_dir)]
        if label_dir:
            targets.append(("label", label_dir))

        for role, target_dir in targets:
            if not os.path.isdir(target_dir):
                print(f"[续跑清理] 目录不存在，跳过: {target_dir}")
                continue

            try:
                with os.scandir(target_dir) as entries:
                    for entry in entries:
                        if not entry.is_file():
                            continue
                        filename = entry.name
                        if not filename.startswith(prefix):
                            continue
                        if not filename.lower().endswith(".tif"):
                            continue
                        try:
                            os.remove(entry.path)
                            print(f"[续跑清理] 删除({split_name}/{role}): {entry.path}")
                            removed += 1
                        except OSError as exc:
                            print(f"[警告] 删除失败: {entry.path} ({exc})")
            except OSError as exc:
                print(f"[警告] 读取目录失败: {target_dir} ({exc})")

    if removed == 0:
        print(f"[续跑清理] 未发现历史切片: tif={tif_path}, 前缀={prefix}")
    print(f"[续跑清理] 半跑切片清理完成: tif={tif_path}, 前缀={prefix}, 删除数={removed}")


def _find_reclip_dir(case_dir: str) -> Optional[str]:
    normalized_names = {n.lower() for n in RECLIP_DIR_CANDIDATES}
    candidates = []
    for name in RECLIP_DIR_CANDIDATES:
        candidates.append(os.path.join(case_dir, name))

    for child in os.listdir(case_dir):
        full_path = os.path.join(case_dir, child)
        if os.path.isdir(full_path) and child.lower() in normalized_names:
            candidates.append(full_path)

    for path in candidates:
        if os.path.isdir(path):
            return path
    return None


def _resolve_shp(case_name: str, case_dir: str, shp_name: Optional[str], extra_roots: Sequence[str]) -> Optional[str]:
    if not shp_name:
        return None

    candidates = [os.path.join(case_dir, shp_name)]
    for root in extra_roots:
        root = _abs_path(root)
        candidates.append(os.path.join(root, case_name, shp_name))
        candidates.append(os.path.join(root, shp_name))

    for path in candidates:
        if os.path.isfile(path):
            return path

    # 回退：当子目录里仅有一个 shp 时，直接使用
    shp_files = [
        os.path.join(case_dir, f)
        for f in os.listdir(case_dir)
        if os.path.isfile(os.path.join(case_dir, f)) and f.lower().endswith(".shp")
    ]
    if len(shp_files) == 1:
        return shp_files[0]

    return None


def _list_tifs(reclip_dir: str) -> List[str]:
    results = []
    for f in sorted(os.listdir(reclip_dir)):
        full = os.path.join(reclip_dir, f)
        if os.path.isfile(full) and f.lower().endswith((".tif", ".tiff")):
            results.append(full)
    return results


def _has_overlap_with_label(geom: ogr.Geometry, label_shp_path: str) -> bool:
    label_ds = ogr.Open(label_shp_path)
    if label_ds is None:
        return False
    label_layer = label_ds.GetLayer()
    if label_layer is None:
        return False

    label_layer.SetSpatialFilter(geom)
    label_layer.ResetReading()
    feature = label_layer.GetNextFeature()
    label_layer.SetSpatialFilter(None)
    label_ds = None
    return feature is not None


def _extract_tif_path_from_feature(feature: ogr.Feature, tif_stem_map: Dict[str, str]) -> Optional[str]:
    for i in range(feature.GetFieldCount()):
        value = feature.GetField(i)
        if not isinstance(value, str):
            continue
        value = os.path.basename(value.strip())
        if not value:
            continue

        stem = os.path.splitext(value)[0].lower()
        if stem in tif_stem_map:
            return tif_stem_map[stem]

    return None


def _list_shps_recursive(root_dir: str) -> List[str]:
    if not os.path.isdir(root_dir):
        return []

    results: List[str] = []
    for walk_root, _dirs, files in os.walk(root_dir):
        for filename in files:
            if filename.lower().endswith(".shp"):
                results.append(os.path.join(walk_root, filename))
    return sorted(results)


def _dedup_paths(paths: Sequence[str]) -> List[str]:
    seen = set()
    ordered = []
    for path in paths:
        norm = os.path.abspath(path)
        if norm in seen:
            continue
        seen.add(norm)
        ordered.append(norm)
    return ordered


def _collect_label_shps_for_case(case_name: str, case_dir: str) -> List[str]:
    found: List[str] = []

    if LABEL_SHP_NAME:
        local = _resolve_shp(case_name, case_dir, LABEL_SHP_NAME, LABEL_SHP_SEARCH_ROOTS) #优先解析固定文件名的标签 shp，避免在后续递归中误收集到其他无关 shp。
        if local:
            found.append(local)
    else:
        # 文件名不固定时，优先从外部目录收集；若外部目录为空再回退到 case 目录。
        for root in LABEL_SHP_SEARCH_ROOTS:
            root_abs = _abs_path(root)
            case_root = os.path.join(root_abs, case_name)
            if os.path.isdir(case_root):
                found.extend(_list_shps_recursive(case_root))
            elif os.path.isdir(root_abs):
                found.extend(_list_shps_recursive(root_abs))

        if not found:
            found.extend(_list_shps_recursive(case_dir))

    deduped = _dedup_paths(found)

    # 防止把影像 shp 本身误作为标签 shp。
    if IMAGE_SHP_NAME:
        image_shp_name = IMAGE_SHP_NAME.lower()
        deduped = [p for p in deduped if os.path.basename(p).lower() != image_shp_name]

    return deduped


def _collect_image_shps_for_case(case_name: str, case_dir: str, label_shp_paths: Sequence[str]) -> List[str]:
    found: List[str] = []

    if IMAGE_SHP_NAME:
        image_shp = _resolve_shp(case_name, case_dir, IMAGE_SHP_NAME, IMAGE_SHP_SEARCH_ROOTS)
        if image_shp:
            found.append(image_shp)
    else:
        # 默认约定：影像 shp 位于各 case 目录，且常与 tif 同名。
        found.extend(_list_shps_recursive(case_dir))
        for root in IMAGE_SHP_SEARCH_ROOTS:
            root_abs = _abs_path(root)
            case_root = os.path.join(root_abs, case_name)
            if os.path.isdir(case_root):
                found.extend(_list_shps_recursive(case_root))

    deduped = _dedup_paths(found)
    label_set = {os.path.abspath(p) for p in label_shp_paths}
    return [p for p in deduped if os.path.abspath(p) not in label_set]


def _labels_overlapping_geom(geom: ogr.Geometry, label_shp_paths: Sequence[str]) -> List[str]:
    overlaps: List[str] = []
    for label_shp in label_shp_paths:
        if _has_overlap_with_label(geom.Clone(), label_shp):
            overlaps.append(label_shp)
    return overlaps


def _pair_tifs_by_image_shp(
    image_shp_path: str,
    label_shp_paths: Sequence[str],
    tif_paths: Sequence[str],
) -> Dict[str, List[str]]:
    tif_stem_map = {os.path.splitext(os.path.basename(p))[0].lower(): p for p in tif_paths}
    paired: Dict[str, set] = {}

    image_ds = ogr.Open(image_shp_path)
    if image_ds is None:
        return {}
    image_layer = image_ds.GetLayer()
    if image_layer is None:
        return {}

    # 回退：若影像 shp 本身和某个 tif 同名，则可直接作为匹配名。
    image_shp_stem = os.path.splitext(os.path.basename(image_shp_path))[0].lower()
    fallback_tif = tif_stem_map.get(image_shp_stem)

    for feat in image_layer:
        geom = feat.GetGeometryRef()
        if geom is None:
            continue

        overlap_labels = _labels_overlapping_geom(geom, label_shp_paths)
        if not overlap_labels:
            continue

        tif_path = _extract_tif_path_from_feature(feat, tif_stem_map) or fallback_tif
        if not tif_path:
            continue

        if tif_path not in paired:
            paired[tif_path] = set()
        paired[tif_path].update(overlap_labels)

    image_ds = None
    return {k: sorted(v) for k, v in paired.items()}


def discover_tasks(data_root: str) -> List[ProcessingTask]:
    data_root = _abs_path(data_root) #获取数据根目录的绝对路径，确保后续访问一致
    tasks: List[ProcessingTask] = [] #初始化任务列表，后续会填充每个待处理 tif 的信息（所在 case、标签 shp 路径等）

    if not os.path.isdir(data_root):
        print(f"[错误] 数据目录不存在: {data_root}")
        return tasks

    for case_name in sorted(os.listdir(data_root)): #遍历数据根目录下的每个子目录（如 E49Mosaic, E50Mosaic），每个子目录代表一个 case
        case_dir = os.path.join(data_root, case_name) #构建 case 目录的完整路径
        if not os.path.isdir(case_dir):
            continue
        if case_name in {"processed", "dataset", "predictions", "raw"}: #跳过一些常见的非 case 目录
            continue

        reclip_dir = _find_reclip_dir(case_dir) #在每个 case 目录下寻找 ReCliped 目录，返回其地址
        if not reclip_dir:
            print(f"[跳过] {case_name}: 未找到 ReCliped 目录")
            continue

        label_shp_paths = _collect_label_shps_for_case(case_name, case_dir) #标签 shp 路径列表，返回全部标签shp地址的列表
        if not label_shp_paths:
            print(f"[跳过] {case_name}: 未找到可用标签 shp")
            continue

        image_shp_paths = _collect_image_shps_for_case(case_name, case_dir, label_shp_paths) # 返回改case目录下的图像shp地址的列表
        tif_paths = _list_tifs(reclip_dir) #返回当前case中 ReCliped 目录下的 tif 文件路径列表，作为后续处理的基础输入
        if not tif_paths:
            print(f"[跳过] {case_name}: ReCliped 中无 tif")
            continue

        # 影像 shp 自动发现模式下，仅保留与 ReCliped 中 tif 同名的 shp。
        if not IMAGE_SHP_NAME:
            tif_stems = {os.path.splitext(os.path.basename(p))[0].lower() for p in tif_paths}
            image_shp_paths = [
                p for p in image_shp_paths
                if os.path.splitext(os.path.basename(p))[0].lower() in tif_stems
            ]

        paired_tifs: Dict[str, List[str]] = {}
        if image_shp_paths:
            merged: Dict[str, set] = {}
            for image_shp_path in image_shp_paths:
                current = _pair_tifs_by_image_shp(image_shp_path, label_shp_paths, tif_paths)
                for tif_path, labels in current.items():
                    if tif_path not in merged:
                        merged[tif_path] = set()
                    merged[tif_path].update(labels)

            paired_tifs = {k: sorted(v) for k, v in merged.items()} 
            if paired_tifs: 
                print(f"[{case_name}] 通过影像 shp 配对到 {len(paired_tifs)} 张 tif（影像 shp 数: {len(image_shp_paths)}）")
            else:
                print(f"[跳过] {case_name}: 影像 shp 与标签 shp 未配对到可用 tif")
                continue

        if not image_shp_paths:
            for tif_path in tif_paths:
                ds = gdal.Open(tif_path)
                if ds is None:
                    continue
                gt = ds.GetGeoTransform() 
                width = ds.RasterXSize
                height = ds.RasterYSize
                bbox = _build_bbox_polygon(gt, width, height)
                overlaps = _labels_overlapping_geom(bbox, label_shp_paths)
                if overlaps:
                    paired_tifs[tif_path] = overlaps
                ds = None
            print(f"[{case_name}] 通过 tif 与标签重叠筛选到 {len(paired_tifs)} 张 tif")

        for tif_path, matched_labels in paired_tifs.items():
            tasks.append(
                ProcessingTask(
                    case_name=case_name,
                    tif_path=tif_path,
                    label_shp_paths=tuple(matched_labels),
                )
            )

    return tasks


def _rasterize_label_to_memory(img_ds: gdal.Dataset, label_shp_paths: Sequence[str]) -> gdal.Dataset:
    width = img_ds.RasterXSize
    height = img_ds.RasterYSize
    proj = img_ds.GetProjection()
    gt = img_ds.GetGeoTransform()

    mask_ds = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
    mask_ds.SetProjection(proj)
    mask_ds.SetGeoTransform(gt)
    mask_band = mask_ds.GetRasterBand(1)
    mask_band.Fill(0)

    bbox = _build_bbox_polygon(gt, width, height)

    for label_shp_path in label_shp_paths:
        shp_ds = ogr.Open(label_shp_path)
        if shp_ds is None:
            continue
        shp_layer = shp_ds.GetLayer()
        if shp_layer is None:
            shp_ds = None
            continue

        shp_layer.SetSpatialFilter(bbox)
        gdal.RasterizeLayer(mask_ds, [1], shp_layer, burn_values=[1])
        shp_layer.SetSpatialFilter(None)
        shp_ds = None

    return mask_ds


def _save_as_tif(output_path: str, array: np.ndarray, projection: str, geotransform, data_type: int) -> None:
    if array.ndim == 2:
        write_array = array[np.newaxis, ...]
    else:
        write_array = array

    bands, height, width = write_array.shape
    driver = gdal.GetDriverByName("GTiff")
    out_ds = driver.Create(output_path, width, height, bands, data_type)
    out_ds.SetProjection(projection)
    out_ds.SetGeoTransform(geotransform)

    for band_idx in range(bands):
        out_ds.GetRasterBand(band_idx + 1).WriteArray(write_array[band_idx])

    out_ds.FlushCache()
    out_ds = None


def _decide_split_from_key(sample_key: str) -> str:
    r = random.Random(f"split:{RANDOM_SEED}:{sample_key}").random()
    if r < TRAIN_RATIO:
        return "train"
    if r < TRAIN_RATIO + TEST_RATIO:
        return "test"
    return "val"


def _process_single_tif(
    task: ProcessingTask,
    split_dirs: Dict[str, Tuple[str, Optional[str]]],
    patch_size: int,
    overlap: int,
    bg_keep_ratio: float,
    shared_counter: Dict[str, int],
    counter_lock: threading.Lock,
    resume_cleanup: bool,
    coco_buffers: Dict[str, Dict[str, List[Dict[str, object]]]],
    coco_ids: Dict[str, Dict[str, int]],
    coco_lock: threading.Lock,
) -> Tuple[str, int, Dict[str, int]]:
    if DEBUG_THREADS:
        thread_name = threading.current_thread().name
        with _THREAD_NAMES_LOCK:
            _THREAD_NAMES.add(thread_name)
    step = max(1, patch_size - overlap)
    rng = random.Random(f"{RANDOM_SEED}:{task.tif_path}")
    split_rng = random.Random(f"{RANDOM_SEED}:{task.tif_path}:split")

    safe_case = _safe_name(task.case_name)
    safe_tif = _safe_name(os.path.splitext(os.path.basename(task.tif_path))[0])
    if resume_cleanup:
        # 续跑时清理半跑切片，避免残留与重复。
        _cleanup_partial_outputs(split_dirs, task.case_name, task.tif_path)

    img_ds = gdal.Open(task.tif_path)
    if img_ds is None:
        return task.tif_path, 0, {"train": 0, "test": 0, "val": 0}

    mask_ds = _rasterize_label_to_memory(img_ds, task.label_shp_paths)

    proj = img_ds.GetProjection()
    base_gt = img_ds.GetGeoTransform()
    img_data_type = img_ds.GetRasterBand(1).DataType
    width = img_ds.RasterXSize
    height = img_ds.RasterYSize

    saved_count = 0
    split_count = {"train": 0, "test": 0, "val": 0}

    label_datasets: List[Tuple[ogr.DataSource, ogr.Layer]] = []
    for label_shp_path in task.label_shp_paths:
        ds = ogr.Open(label_shp_path)
        if ds is None:
            continue
        layer = ds.GetLayer()
        if layer is None:
            continue
        label_datasets.append((ds, layer))

    inv_ok, inv_gt = _invert_geotransform(base_gt)
    if not inv_ok:
        img_ds = None
        mask_ds = None
        return task.tif_path, 0, split_count

    kept_coords: List[Tuple[int, int]] = []
    for y in range(0, height - patch_size + 1, step):
        for x in range(0, width - patch_size + 1, step):
            mask_patch = mask_ds.ReadAsArray(x, y, patch_size, patch_size)
            if mask_patch is None:
                continue
            if np.sum(mask_patch) == 0 and rng.random() > bg_keep_ratio:
                continue
            kept_coords.append((x, y))

    if not kept_coords:
        img_ds = None
        mask_ds = None
        return task.tif_path, 0, split_count

    split_rng.shuffle(kept_coords)
    total = len(kept_coords)
    n_train = int(total * TRAIN_RATIO)
    n_test = int(total * TEST_RATIO)
    n_val = int(total * VAL_RATIO)
    remainder = total - (n_train + n_test + n_val)
    for split_name in ("train", "test", "val"):
        if remainder <= 0:
            break
        if split_name == "train":
            n_train += 1
        elif split_name == "test":
            n_test += 1
        else:
            n_val += 1
        remainder -= 1

    split_bounds = {
        "train": (0, n_train),
        "test": (n_train, n_train + n_test),
        "val": (n_train + n_test, n_train + n_test + n_val),
    }

    for idx, (x, y) in enumerate(kept_coords):
        split_name = "val"
        if split_bounds["train"][0] <= idx < split_bounds["train"][1]:
            split_name = "train"
        elif split_bounds["test"][0] <= idx < split_bounds["test"][1]:
            split_name = "test"

        img_patch = img_ds.ReadAsArray(x, y, patch_size, patch_size)
        mask_patch = mask_ds.ReadAsArray(x, y, patch_size, patch_size)

        if img_patch is None or mask_patch is None:
            continue

        new_top_left_x = base_gt[0] + x * base_gt[1] + y * base_gt[2]
        new_top_left_y = base_gt[3] + x * base_gt[4] + y * base_gt[5]
        new_gt = (new_top_left_x, base_gt[1], base_gt[2], new_top_left_y, base_gt[4], base_gt[5])

        with counter_lock:
            patch_id = shared_counter["value"]
            shared_counter["value"] += 1

        filename = f"{safe_case}_{safe_tif}_{patch_id:08d}.tif"

        img_out_path = os.path.join(split_dirs[split_name][0], filename)

        _save_as_tif(img_out_path, img_patch, proj, new_gt, img_data_type)
        if SAVE_MASK_TIFS and split_dirs[split_name][1]:
            mask_out_path = os.path.join(split_dirs[split_name][1], filename)
            _save_as_tif(mask_out_path, mask_patch.astype(np.uint8), proj, new_gt, gdal.GDT_Byte)

        patch_bbox = _build_bbox_polygon(new_gt, patch_size, patch_size)
        coco_segments: List[Dict[str, object]] = []
        for ds, layer in label_datasets:
            layer.SetSpatialFilter(patch_bbox)
            layer.ResetReading()
            for feat in layer:
                geom = feat.GetGeometryRef()
                if geom is None:
                    continue
                intersected = geom.Intersection(patch_bbox)
                if intersected is None or intersected.IsEmpty():
                    continue

                segments = _geom_to_coco_segments(intersected, inv_gt, x, y)
                if not segments:
                    continue

                bbox, area = _segments_to_bbox_and_area(segments)
                if bbox[2] <= 0 or bbox[3] <= 0:
                    continue

                coco_segments.append({
                    "segments": segments,
                    "bbox": bbox,
                    "area": area,
                })

            layer.SetSpatialFilter(None)

        with coco_lock:
            image_id = coco_ids[split_name]["image"]
            coco_ids[split_name]["image"] += 1
            coco_buffers[split_name]["images"].append({
                "id": image_id,
                "file_name": f"{split_name}/{filename}",
                "width": patch_size,
                "height": patch_size,
            })

            for seg in coco_segments:
                annotation_id = coco_ids[split_name]["annotation"]
                coco_ids[split_name]["annotation"] += 1
                coco_buffers[split_name]["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "segmentation": seg["segments"],
                    "bbox": seg["bbox"],
                    "area": seg["area"],
                    "iscrowd": 0,
                })

        saved_count += 1
        split_count[split_name] += 1

    print(
        f"[分流] {os.path.basename(task.tif_path)} -> "
        f"总计={saved_count} | "
        f"train={split_count['train']} | "
        f"test={split_count['test']} | "
        f"val={split_count['val']}"
    )

    for ds, _layer in label_datasets:
        ds = None

    img_ds = None
    mask_ds = None
    return task.tif_path, saved_count, split_count


def _prepare_dataset_dirs(dataset_dir: str, clean: bool = True) -> Dict[str, Tuple[str, Optional[str]]]:
    dataset_dir = _abs_path(dataset_dir)

    if clean:
        if os.path.isdir(dataset_dir):
            shutil.rmtree(dataset_dir)

    split_dirs: Dict[str, Tuple[str, Optional[str]]] = {}
    for split_name in ("train", "test", "val"):
        img_dir = os.path.join(dataset_dir, COCO_IMAGES_DIRNAME, split_name)
        label_dir = None
        os.makedirs(img_dir, exist_ok=True)
        if SAVE_MASK_TIFS:
            label_dir = os.path.join(dataset_dir, split_name, "label")
            os.makedirs(label_dir, exist_ok=True)
        split_dirs[split_name] = (img_dir, label_dir)

    return split_dirs


def _count_output_tifs(dataset_dir: str, role: str = "image") -> int:
    dataset_dir = _abs_path(dataset_dir)
    total = 0
    for split_name in ("train", "test", "val"):
        if role == "image":
            target_dir = os.path.join(dataset_dir, COCO_IMAGES_DIRNAME, split_name)
        else:
            target_dir = os.path.join(dataset_dir, split_name, role)
        if not os.path.isdir(target_dir):
            continue
        try:
            with os.scandir(target_dir) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.lower().endswith(".tif"):
                        total += 1
        except OSError as exc:
            print(f"[警告] 统计失败: {target_dir} ({exc})")
    return total


def _count_output_tifs_by_split(dataset_dir: str, role: str = "image") -> Dict[str, int]:
    dataset_dir = _abs_path(dataset_dir)
    counts = {"train": 0, "test": 0, "val": 0}
    for split_name in ("train", "test", "val"):
        if role == "image":
            target_dir = os.path.join(dataset_dir, COCO_IMAGES_DIRNAME, split_name)
        else:
            target_dir = os.path.join(dataset_dir, split_name, role)
        if not os.path.isdir(target_dir):
            continue
        try:
            with os.scandir(target_dir) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.lower().endswith(".tif"):
                        counts[split_name] += 1
        except OSError as exc:
            print(f"[警告] 统计失败: {target_dir} ({exc})")
    return counts


def preprocess_all_cases() -> None:
    # 校验分流比例，避免后续按比例切分出错
    if abs((TRAIN_RATIO + TEST_RATIO + VAL_RATIO) - 1.0) > 1e-9:
        print("错误：TRAIN_RATIO + TEST_RATIO + VAL_RATIO 必须等于 1.0")
        return

    # 扫描数据目录并生成待处理任务列表（每个 task 对应一个 tif）
    print("开始扫描数据目录...")
    tasks = discover_tasks(DATA_ROOT) #扫描数据目录，发现待处理的 tif 文件和对应的标签 shp，生成任务列表
    if not tasks:
        print("未发现可处理任务，请检查 DATA_ROOT、ReCliped 路径和标签 shp 配置。")
        return

    manifest_path = _manifest_path(OUTPUT_DATASET_DIR)
    manifest_meta = _build_manifest_meta()
    manifest_exists = os.path.isfile(manifest_path)
    if CLEAN_OUTPUT_DIRS:
        manifest_data = {"version": 1, "meta": manifest_meta, "completed": [], "failed": []}
        completed_tifs: set = set()
        failed_tifs: set = set()
        meta_ok = True
    else:
        manifest_data, completed_tifs, failed_tifs, meta_ok = _load_manifest(manifest_path, manifest_meta)
        if not manifest_exists:
            print("[提示] 未找到清单，将创建新清单并从头处理。")

    if not meta_ok:
        print("[提示] 清单参数不一致，将从头处理且不执行半跑清理。")
        completed_tifs = set()
        failed_tifs = set()
        manifest_data = {"version": 1, "meta": manifest_meta, "completed": [], "failed": []}

    if not CLEAN_OUTPUT_DIRS and (not manifest_exists or not meta_ok):
        _save_manifest(manifest_path, manifest_data)

    if completed_tifs:
        pending_tasks = [t for t in tasks if t.tif_path not in completed_tifs]
        skipped = len(tasks) - len(pending_tasks)
        if skipped > 0:
            print(f"[续跑] 跳过已完成 tif: {skipped}")
        tasks = pending_tasks

    print(f"共发现 {len(tasks)} 个待处理 tif。")

    # 准备输出目录（可选清空旧数据）
    split_dirs = _prepare_dataset_dirs(OUTPUT_DATASET_DIR, clean=CLEAN_OUTPUT_DIRS)
    if CLEAN_OUTPUT_DIRS:
        _save_manifest(manifest_path, manifest_data)

    coco_paths = _get_coco_annotation_paths(OUTPUT_DATASET_DIR)
    coco_buffers = {"train": {"images": [], "annotations": []}, "test": {"images": [], "annotations": []}, "val": {"images": [], "annotations": []}}
    coco_ids = {"train": {"image": 1, "annotation": 1}, "test": {"image": 1, "annotation": 1}, "val": {"image": 1, "annotation": 1}}

    if not CLEAN_OUTPUT_DIRS:
        prefixes = set()
        for t in tasks:
            safe_case = _safe_name(t.case_name)
            safe_tif = _safe_name(os.path.splitext(os.path.basename(t.tif_path))[0])
            prefixes.add(f"{safe_case}_{safe_tif}_")

        for split_name, path in coco_paths.items():
            existing = _load_coco_json(path)
            kept_images = []
            removed_image_ids = set()
            for img in existing.get("images", []):
                file_name = img.get("file_name", "")
                base_name = os.path.basename(file_name)
                if any(base_name.startswith(pfx) for pfx in prefixes):
                    removed_image_ids.add(img.get("id"))
                else:
                    kept_images.append(img)

            kept_annotations = [
                ann for ann in existing.get("annotations", [])
                if ann.get("image_id") not in removed_image_ids
            ]

            coco_buffers[split_name]["images"].extend(kept_images)
            coco_buffers[split_name]["annotations"].extend(kept_annotations)

            if kept_images:
                coco_ids[split_name]["image"] = max(img.get("id", 0) for img in kept_images) + 1
            if kept_annotations:
                coco_ids[split_name]["annotation"] = max(ann.get("id", 0) for ann in kept_annotations) + 1

    print(f"开始并行切片并写入数据集，线程数: {MAX_WORKERS}")

    resume_cleanup = (not CLEAN_OUTPUT_DIRS) and manifest_exists and meta_ok

    # 多线程共享计数器，确保切片文件名不冲突
    shared_counter = {"value": 0}
    counter_lock = threading.Lock()
    coco_lock = threading.Lock()

    total_saved = 0
    total_split_count = {"train": 0, "test": 0, "val": 0}
    # 多线程并发处理每个 tif
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for task in tasks:
            future = executor.submit(
                _process_single_tif,
                task,
                split_dirs,
                PATCH_SIZE,
                OVERLAP,
                BACKGROUND_KEEP_RATIO,
                shared_counter,
                counter_lock,
                resume_cleanup,
                coco_buffers,
                coco_ids,
                coco_lock,
            )
            futures[future] = task

        # 汇总各线程的处理结果
        for future in as_completed(futures):
            task = futures[future]
            try:
                tif_path, saved, split_count = future.result()
            except Exception as exc:
                tif_path = task.tif_path
                print(f"[失败] {os.path.basename(tif_path)} -> {exc}")
                failed_tifs.add(tif_path)
                manifest_data["failed"] = sorted(failed_tifs)
                _save_manifest(manifest_path, manifest_data)
                continue

            total_saved += saved
            total_split_count["train"] += split_count["train"]
            total_split_count["test"] += split_count["test"]
            total_split_count["val"] += split_count["val"]
            print(f"[完成] {os.path.basename(tif_path)} -> {saved} 张切片")

            completed_tifs.add(tif_path)
            if tif_path in failed_tifs:
                failed_tifs.remove(tif_path)
            manifest_data["completed"] = sorted(completed_tifs)
            manifest_data["failed"] = sorted(failed_tifs)
            _save_manifest(manifest_path, manifest_data)

    if DEBUG_THREADS:
        with _THREAD_NAMES_LOCK:
            names = sorted(_THREAD_NAMES)
        print(f"[调试] 线程池线程数: {len(names)}")
        print(f"[调试] 线程池线程名: {names}")

    # 没有有效样本时直接提示并退出
    if total_saved == 0:
        print("未生成有效切片，请检查标签与影像是否重叠。")
        return

    # 输出 COCO
    for split_name, path in coco_paths.items():
        data = {
            "images": coco_buffers[split_name]["images"],
            "annotations": coco_buffers[split_name]["annotations"],
            "categories": COCO_CATEGORIES,
        }
        _save_coco_json(path, data)

    # 输出总计与分流统计
    total_image_count = _count_output_tifs(OUTPUT_DATASET_DIR, role="image")
    total_image_by_split = _count_output_tifs_by_split(OUTPUT_DATASET_DIR, role="image")
    print(f"写入完成！本次产生 {total_saved} 对样本。")
    print(f"数据集总计(image): {total_image_count} 对样本。")
    print(
        "数据集总计(image, 按目录): "
        f"train={total_image_by_split['train']} | "
        f"test={total_image_by_split['test']} | "
        f"val={total_image_by_split['val']}"
    )
    print(
        "数据集分流统计(流式近似): "
        f"train={total_split_count['train']} | "
        f"test={total_split_count['test']} | "
        f"val={total_split_count['val']}"
    )


def main() -> None:
    args = _build_arg_parser().parse_args() #定制规则. 读终端的配置-> 是一个字典
    if args.config:
        yaml_cfg = load_yaml_config(args.config) #读配置文件的配置->一个字典，包含了yaml文件中的内容
        _apply_config_overrides(yaml_cfg.get("reprocess", {})) #把yaml文件中的配置覆盖到全局变量中
    _apply_runtime_overrides(args) #把终端的配置覆盖到全局变量中，优先级高于yaml文件

    gdal.UseExceptions() #启用 GDAL 异常，方便调试

    print(f"[配置] DATA_ROOT = {_abs_path(DATA_ROOT)}") #输出最终生效的配置，方便确认和调试
    print(f"[配置] OUTPUT_DATASET_DIR = {_abs_path(OUTPUT_DATASET_DIR)}") #输出最终生效的配置，方便确认和调试
    print(f"[配置] LABEL_SHP_SEARCH_ROOTS = {[ _abs_path(p) for p in LABEL_SHP_SEARCH_ROOTS ]}") #输出最终生效的配置，方便确认和调试
    print(f"[配置] CLEAN_OUTPUT_DIRS = {CLEAN_OUTPUT_DIRS}") #输出最终生效的配置，方便确认和调试

    preprocess_all_cases() #执行预处理主流程


if __name__ == "__main__":
    main()
