import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classes import CLASS_NAMES, KAGGLE_DATASET_SLUG


DEFAULT_OUTPUT_DIR = Path("data/raw/bone-marrow-cell-classification")
STREAM_CHUNK_SIZE = 1024 * 1024


def has_kaggle_credentials() -> bool:
    token_file = Path.home() / ".kaggle" / "kaggle.json"
    return token_file.exists()


def load_kaggle_credentials() -> tuple[str, str]:
    token_file = Path.home() / ".kaggle" / "kaggle.json"
    with token_file.open("r", encoding="utf-8") as file:
        token = json.load(file)
    return token["username"], token["key"]


def kaggle_command() -> list[str]:
    executable = shutil.which("kaggle")
    if executable:
        return [executable]

    venv_script = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    if venv_script.exists():
        return [str(venv_script)]

    raise FileNotFoundError(
        "Kaggle CLI bulunamadi. Once `pip install -r requirements.txt` komutunu calistirin."
    )


def find_class_directories(data_dir: Path) -> list[Path]:
    class_set = set(CLASS_NAMES)
    return sorted(path for path in data_dir.rglob("*") if path.is_dir() and path.name in class_set)


def stream_download_dataset(dataset: str, output_dir: Path) -> Path:
    username, key = load_kaggle_credentials()
    owner, dataset_name = dataset.split("/", 1)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{dataset_name}"
    zip_path = output_dir / f"{dataset_name}.zip"

    print(f"Kaggle veri seti stream ile indiriliyor: {dataset}")
    with requests.get(url, auth=(username, key), stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", "0"))
        downloaded = 0
        last_reported = -1
        with zip_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=STREAM_CHUNK_SIZE):
                if not chunk:
                    continue
                file.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = int((downloaded / total) * 100)
                    if percent >= last_reported + 5:
                        print(f"Indirme: %{percent} ({downloaded / (1024 ** 3):.2f} GB)")
                        last_reported = percent

    print(f"ZIP indirildi: {zip_path}")
    return zip_path


def extract_zip(zip_path: Path, output_dir: Path, keep_zip: bool) -> None:
    print("ZIP aciliyor...")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(output_dir)
    print("ZIP acma tamamlandi.")
    if not keep_zip:
        zip_path.unlink(missing_ok=True)


def download_dataset(dataset: str, output_dir: Path, force: bool, keep_zip: bool, use_cli: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_class_dirs = find_class_directories(output_dir)
    if existing_class_dirs and not force:
        print(f"Veri seti zaten hazir gorunuyor: {output_dir}")
        print(f"Bulunan sinif klasoru sayisi: {len(existing_class_dirs)}")
        return

    if not has_kaggle_credentials():
        raise FileNotFoundError(
            "Kaggle API token bulunamadi. Kaggle > Account > Create New Token ile "
            "`kaggle.json` dosyasini indirin ve `C:\\Users\\<kullanici>\\.kaggle\\kaggle.json` "
            "konumuna koyun."
        )

    print(f"Hedef klasor: {output_dir}")
    if use_cli:
        command = [
            *kaggle_command(),
            "datasets",
            "download",
            "-d",
            dataset,
            "-p",
            str(output_dir),
            "--unzip",
        ]
        if force:
            command.append("--force")

        print(f"Kaggle CLI ile veri seti indiriliyor: {dataset}")
        subprocess.run(command, check=True)
    else:
        zip_path = stream_download_dataset(dataset, output_dir)
        extract_zip(zip_path, output_dir, keep_zip)

    class_dirs = find_class_directories(output_dir)
    if len(class_dirs) != len(CLASS_NAMES):
        found = ", ".join(path.name for path in class_dirs) or "yok"
        raise RuntimeError(
            f"Indirme tamamlandi ama 21 sinif klasoru dogrulanamadi. Bulunanlar: {found}"
        )

    print("Indirme ve sinif klasoru dogrulamasi tamamlandi.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kaggle bone marrow veri setini indirir.")
    parser.add_argument("--dataset", default=KAGGLE_DATASET_SLUG)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--force", action="store_true", help="Var olan dosyalarin uzerine indir.")
    parser.add_argument("--keep-zip", action="store_true", help="Indirilen ZIP dosyasini silme.")
    parser.add_argument("--use-cli", action="store_true", help="Streaming yerine Kaggle CLI kullan.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    try:
        download_dataset(args.dataset, Path(args.output_dir), args.force, args.keep_zip, args.use_cli)
    except Exception as exc:
        print(f"Hata: {exc}")
        raise SystemExit(1) from exc
