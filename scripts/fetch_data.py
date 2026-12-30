"""Download the raw data from NASA and check it. `python -m scripts.fetch_data`

If the download is blocked, get CMAPSSData.zip from the dataset page in the README and run
`python -m scripts.fetch_data path/to/CMAPSSData.zip`."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

from pdm import ingest
from pdm.config import RAW

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"


def main():
    if len(sys.argv) > 1:
        blob = Path(sys.argv[1]).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=120) as r:
            blob = r.read()
    RAW.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for n in z.namelist():
            if n.endswith(".txt"):
                (RAW / Path(n).name).write_bytes(z.read(n))
    ingest.verify_checksums()
    print("Data ready in", RAW)


if __name__ == "__main__":
    main()
