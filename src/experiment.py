import logging
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp


def config_path_for(config_path, work_dir):
    if config_path is not None:
        return config_path
    if work_dir:
        archived = Path(work_dir) / "config.yaml"
        if archived.is_file():
            return str(archived)
    return "configs/train_default.yaml"


def select_work_dir(config, source_config, override=None, *, training=False):
    value = override or config.get("work_dir")
    if value:
        return Path(value).resolve()

    root = config.get("work_dir_root")
    if not root:
        return None
    if not training:
        raise ValueError("Select the experiment with --work-dir or pass its saved config.yaml with --config")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(source_config).stem
    root_dir = Path(root).resolve()
    root_dir.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{stem}_{timestamp}_", dir=root_dir))


def configure_work_dir(config, work_dir):
    if work_dir is None:
        return
    previous = config.get("work_dir")
    config["work_dir"] = work_dir.as_posix()
    for section, key, default in (
        ("checkpoint", "save_dir", "weights"),
        ("predict", "output_dir", "predictions"),
        ("evaluate", "pred_dir", "predictions"),
        ("visualization", "save_dir", "vis_data/vis_image"),
        ("tensorboard", "log_dir", "vis_data/tensorboard"),
    ):
        target = config.setdefault(section, {})
        path = Path(target.get(key, default))
        if previous and path.is_absolute() and path.is_relative_to(previous):
            path = path.relative_to(previous)
        target[key] = (work_dir / path).as_posix()


def save_config(config, work_dir):
    import yaml

    path = work_dir / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


@contextmanager
def experiment_logger(work_dir, phase):
    logger = logging.Logger("resunet", level=logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.StreamHandler(sys.stdout)]
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(work_dir / f"{phase}.log", encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        yield logger
    except Exception:
        logger.exception("%s failed", phase)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
