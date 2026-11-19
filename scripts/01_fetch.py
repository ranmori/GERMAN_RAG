"""Step 1: download the German law texts as XML from gesetze-im-internet.de.

Each law lives at https://www.gesetze-im-internet.de/<slug>/xml.zip
We keep the XML (not the HTML) because it already marks up section
boundaries: one <norm> element == one paragraph (§).

Re-run this any time; it overwrites. Laws get amended, and the XML is
the current consolidated version.
"""
import io                     # in-memory byte buffer, so the zip can be opened without a temp file
import urllib.request         # stdlib HTTP client; no `requests` dependency needed for one GET
import zipfile                # reads the .zip archive the server returns
from pathlib import Path      # OS-independent path handling (this runs on Windows)

# Where the downloads land: <project root>/data/raw.
# __file__ = this script -> .resolve() makes it absolute (so the path is
# correct no matter which directory you run from) -> .parent is scripts/ ->
# .parent.parent is the project root.
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

# slug -> why we want it
# The key is the URL slug used by gesetze-im-internet.de; the value is a
# comment for humans only and is never sent anywhere.
LAWS = {
    "arbzg":  "Arbeitszeitgesetz - working time",        # hours, breaks, rest periods
    "milog":  "Mindestlohngesetz - minimum wage",        # statutory minimum wage
    "burlg":  "Bundesurlaubsgesetz - annual leave",      # holiday entitlement
    "entgfg": "Entgeltfortzahlungsgesetz - sick pay",    # continued pay while ill
    "estg":   "Einkommensteuergesetz - only need 3b, night/Sunday premiums",  # filtered in step 2
}


def fetch(slug: str) -> None:
    """Download one law's xml.zip and unpack it into data/raw/<slug>/."""
    url = f"https://www.gesetze-im-internet.de/{slug}/xml.zip"  # the published download URL pattern
    dest = RAW / slug                                            # one directory per law
    dest.mkdir(parents=True, exist_ok=True)                      # create it; parents=True builds data/raw too, exist_ok=True makes re-runs safe

    # A generic client name on purpose: no personal details go to the server.
    req = urllib.request.Request(url, headers={"User-Agent": "law-rag/0.1"})  # some servers reject the default Python UA
    with urllib.request.urlopen(req, timeout=60) as resp:   # open the connection; timeout stops a dead server hanging the script forever
        blob = resp.read()                                  # read the whole response body into memory (these files are small, a few hundred KB)

    (dest / "xml.zip").write_bytes(blob)        # keep the original archive, so a parsing bug can be re-investigated without re-downloading
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:  # wrap the bytes as a file-like object and read it as a zip, no disk round-trip
        zf.extractall(dest)                        # unpack every member (the XML, plus any images) next to the zip

    xmls = list(dest.glob("*.xml"))   # find what we actually got; the XML filename is a BJNR number we don't know in advance
    # Progress line: fixed-width slug, thousands-separated byte count, and the
    # XML we will hand to step 2 -- enough to spot a truncated download.
    print(f"  {slug:7s} {len(blob):>8,d} bytes -> {xmls[0].name}")


# Only run the download when executed directly (`py scripts/01_fetch.py`),
# not when another module imports fetch().
if __name__ == "__main__":
    print(f"Downloading {len(LAWS)} laws into {RAW}")
    for slug in LAWS:          # iterating a dict yields its keys, i.e. the slugs
        fetch(slug)            # sequential on purpose: 5 small files, politeness over speed
    print("done")
