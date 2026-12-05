"""Сохранить каталог серии и снимок локального журнала MLflow в ZIP."""
import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def keep(path):
    name = path.name.lower()
    return (not path.is_symlink() and not path.is_junction()
            and not name.startswith(".") and name not in {"__pycache__", "thumbs.db", "desktop.ini"}
            and not name.endswith((".lock", "-wal", "-shm", "-journal", ".tmp", ".pyc", "~")))


def add_tree(archive, directory, root):
    for folder, dirs, filenames in os.walk(directory):
        folder = Path(folder)
        dirs[:] = sorted(d for d in dirs if keep(folder / d))
        archive.write(folder, folder.relative_to(root))
        for name in sorted(filenames):
            file = folder / name
            if keep(file) and file.is_file():
                archive.write(file, file.relative_to(root))


def pack(run_dir, destination):
    root = Path.cwd().resolve()
    run_dir, destination = run_dir.resolve(), destination.resolve()
    store = root / "tracking"
    artifacts, db = store / "artifacts", store / "mlflow.db"
    if run_dir.parent != root / "runs" or not run_dir.is_dir():
        raise ValueError("Ожидается существующий каталог runs/<run_id> в корне проекта")
    if not artifacts.is_dir() or not db.is_file():
        raise FileNotFoundError("Для упаковки нужны tracking/artifacts и tracking/mlflow.db")
    if (destination.suffix.lower() != ".zip" or destination.is_relative_to(run_dir)
            or destination.is_relative_to(store)):
        raise ValueError("Выберите .zip вне каталогов серии и tracking")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        snapshot, staging = Path(temp) / "mlflow.db", Path(temp) / "series.zip"
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(snapshot)) as dst:
                src.backup(dst)
        with ZipFile(staging, "w", compression=ZIP_DEFLATED) as archive:
            add_tree(archive, run_dir, root)
            archive.write(snapshot, "tracking/mlflow.db")
            add_tree(archive, artifacts, root)
        staging.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(pack(args.run_dir, args.destination))
