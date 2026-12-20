from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DRIVE_DOWNLOAD = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
FILES = (
    (
        "ft_flip_1.0_42.pt",
        DRIVE_DOWNLOAD + "1yfBKbv0nAl5vP_TRkoy4L6teUyLlpoWM",
        "795c6039ea727f2a1f65cb2b42a452e7798fedf3a5401235c6ee587735136801",
    ),
    (
        "summary.csv",
        DRIVE_DOWNLOAD + "1CrmO_2SA_bw2n_bp6wDek5P35gP8r8aH",
        "55efe6befdfc60aa9fb1b8a4c9f182bd7484129dd3c2278ba10938092421e1f4",
    ),
    (
        "face_detection_yunet_2023mar.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    for name, url, expected in FILES:
        path = ARTIFACTS / name
        if not path.exists():
            with NamedTemporaryFile(dir=ARTIFACTS, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with urlopen(url, timeout=60) as response:
                        copyfileobj(response, stream)
                    stream.flush()
                    if sha256(temporary) != expected:
                        raise ValueError(f"{name}: SHA256 mismatch")
                    temporary.chmod(0o644)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        if sha256(path) != expected:
            raise ValueError(f"{path}: SHA256 mismatch")
        print(f"{name}: SHA256 verified")


if __name__ == "__main__":
    main()
