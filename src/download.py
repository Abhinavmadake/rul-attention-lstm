import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
TARGET = Path(__file__).resolve().parent.parent / "data" / "raw" / "cmapss"


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read()))
    inner_name = next(name for name in outer.namelist() if name.endswith("CMAPSSData.zip"))
    zipfile.ZipFile(io.BytesIO(outer.read(inner_name))).extractall(TARGET)
    print(f"C-MAPSS extracted to {TARGET}")


if __name__ == "__main__":
    main()
