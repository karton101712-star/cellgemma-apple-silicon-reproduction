"""Fetch the original GEO matrix by checked byte ranges, then validate the gzip stream."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile
import os
import time

root = Path(__file__).resolve().parent / "data"
url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl/GSE133344_filtered_matrix.mtx.gz"
size = 1130430845
step = 8 * 1024**2
dest = root / Path(url).name
if dest.exists() and dest.stat().st_size == size:
    subprocess.run(["gzip", "-t", dest], check=True)
    raise SystemExit
parts = root / ".matrix-ranges"
parts.mkdir(exist_ok=True)
def fetch(start):
    end = min(start + step, size) - 1
    part = parts / str(start)
    if part.exists() and part.stat().st_size == end - start + 1:
        return
    pending = part.with_suffix(".part")
    header = part.with_suffix(".hdr")
    incoming = part.with_suffix(".incoming")
    response = part.with_suffix(".response")
    expected = end-start+1
    original_range = f"bytes {start}-{end}/{size}"
    if pending.exists() and (not header.exists() or original_range not in header.read_text().lower()
                             or pending.stat().st_size>expected):
        pending.unlink()
    for retry in range(16):
        offset = start + (pending.stat().st_size if pending.exists() else 0)
        if offset<=end:
            incoming.unlink(missing_ok=True)
            response.unlink(missing_ok=True)
            subprocess.run(["curl","-L","-fsS","--max-time","420","--connect-timeout","15","-r",f"{offset}-{end}",
                            "-D",response,"-o",incoming,f"{url}?chunk={offset}&try={retry}"],capture_output=True)
            verified = response.exists() and f"bytes {offset}-{end}/{size}" in response.read_text().lower()
            if verified and incoming.exists() and 0<incoming.stat().st_size<=end-offset+1:
                header.write_text(original_range)
                with incoming.open("rb") as source, pending.open("ab") as stream:
                    shutil.copyfileobj(source,stream)
            incoming.unlink(missing_ok=True)
            response.unlink(missing_ok=True)
        if pending.exists() and pending.stat().st_size == expected:
            pending.replace(part)
            header.unlink(missing_ok=True)
            return
        time.sleep(min(40, 3*(retry+1)))
    raise RuntimeError(f"Failed range {start}")
with ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch,range(0,size,step)))
with tempfile.NamedTemporaryFile(dir=root,delete=False) as stream:
    tmp = Path(stream.name)
    for start in range(0,size,step):
        with (parts / str(start)).open("rb") as f:
            shutil.copyfileobj(f,stream)
subprocess.run(["gzip","-t",tmp],check=True)
os.replace(tmp,dest)
for start in range(0,size,step):
    (parts/str(start)).unlink()
parts.rmdir()
print("verified gzip",size)
