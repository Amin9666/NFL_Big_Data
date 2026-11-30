import kagglehub

from src.config import COMPETITION, DATA_RAW


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    path = kagglehub.competition_download(COMPETITION, output_dir=str(DATA_RAW / COMPETITION))
    print(f"Competition files in: {path}")
    for f in sorted(DATA_RAW.rglob("*")):
        if f.is_file() and f.name != ".gitkeep":
            print(f"  {f.relative_to(DATA_RAW)}  {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
