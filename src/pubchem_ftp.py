"""Streaming reads of the official PubChem FTP files (Compound/Extras, public domain), without storing them on disk.
Used by scripts/build_pubchem_popularity.py and scripts/build_tier_popularity.py."""
import http.client
import io
import time
import urllib.request
import zlib

import pandas as pd

FTP = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/"
CHUNK = 5_000_000


class ResumableGunzip(io.RawIOBase):
    """The decompressed bytes of a remote .gz file. A dropped connection is reopened with an HTTP Range request at
    the next compressed byte and fed to the same decompressor, so nothing is read twice or lost."""

    def __init__(self, url: str, retries: int = 20):
        self.url, self.retries, self.offset = url, retries, 0
        self.inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self.pending, self.response, self.eof = b"", None, False

    def _raw(self, size: int) -> bytes:
        for attempt in range(self.retries + 1):
            try:
                if self.response is None:
                    request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.offset}-"})
                    self.response = urllib.request.urlopen(request, timeout=300)
                data = self.response.read(size)
                self.offset += len(data)
                return data
            except (OSError, http.client.HTTPException) as error:
                self.response = None
                if attempt == self.retries:
                    raise
                print(f"  connection lost at byte {self.offset:,} ({error!r}); retry {attempt + 1}", flush=True)
                time.sleep(min(60, 5 * (attempt + 1)))
        return b""

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while not self.pending and not self.eof:
            raw = self._raw(1 << 20)
            if not raw:
                self.pending, self.eof = self.inflate.flush(), True
                break
            self.pending = self.inflate.decompress(raw)
            while self.inflate.unused_data:  # a multi-member .gz: the next member starts here
                rest = self.inflate.unused_data
                self.inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
                self.pending += self.inflate.decompress(rest)
        n = min(len(buffer), len(self.pending))
        buffer[:n], self.pending = self.pending[:n], self.pending[n:]
        return n


def stream(name: str, usecols, limit: int | None, chunk: int = CHUNK):
    """Chunks of the tab-separated file `name` read straight from the FTP over HTTPS."""
    handle = io.BufferedReader(ResumableGunzip(FTP + name), buffer_size=1 << 20)
    reader = pd.read_csv(handle, sep="\t", header=None, usecols=usecols, chunksize=chunk, dtype=str,
                         quoting=3, nrows=limit, on_bad_lines="skip", engine="c")
    yield from reader
