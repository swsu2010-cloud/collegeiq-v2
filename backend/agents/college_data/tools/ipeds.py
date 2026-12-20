"""Read the IPEDS 2023 public-use files. No database or model access."""
import csv
import io
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from ..config import COLLEGES, MAJORS

YEAR = 2023
FIELDS = {
    "HD2023": "UNITID INSTNM CITY STABBR CONTROL LOCALE WEBADDR",
    "ADM2023": "UNITID APPLCN ADMSSN SATVR25 SATVR75 SATMT25 SATMT75 ACTCM25 ACTCM75",
    "IC2023_AY": "UNITID TUITION2 TUITION3 FEE2 FEE3 CHG5AY3",
    "C2023_A": "UNITID CIPCODE MAJORNUM AWLEVEL CTOTALT",
}


def url(code):
    return f"https://nces.ed.gov/ipeds/datacenter/data/{code}.zip"


def download(folder: Path):
    """Cache complete archives only. Keep existing inputs for reproducible reruns."""
    folder.mkdir(parents=True, exist_ok=True)
    for code in FIELDS:
        path = folder / f"{code}.zip"
        if path.exists():
            continue
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            with urlopen(url(code), timeout=90) as response, staged.open("wb") as out:
                shutil.copyfileobj(response, out)
            with ZipFile(staged) as archive:
                if archive.testzip():
                    raise ValueError(f"Corrupt archive: {code}")
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def rows(folder, code):
    with ZipFile(folder / f"{code}.zip") as archive:
        files = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        revised = [n for n in files if n.lower().endswith("_rv.csv")]
        files = revised or files
        if len(files) != 1:
            raise ValueError(f"{code}: expected exactly one CSV")
        with archive.open(files[0]) as raw:
            encoding = "utf-8-sig" if raw.peek(3).startswith(b"\xef\xbb\xbf") else "cp1252"
            reader = csv.reader(io.TextIOWrapper(raw, encoding=encoding, newline=""))
            headers = [h.strip().upper() for h in next(reader, [])]
            keys = FIELDS[code].split()
            missing = set(keys) - set(headers)
            if missing:
                raise ValueError(f"{code}: missing columns {sorted(missing)}")
            indices = {k: headers.index(k) for k in keys}
            seen = set()
            for line in reader:
                if not line or not any(line):
                    continue
                uid = int(line[indices["UNITID"]])
                if uid not in COLLEGES:
                    continue
                if len(line) < max(indices.values()) + 1:
                    raise ValueError(f"{code}: truncated row {reader.line_num}")
                if uid in seen and code != "C2023_A":
                    raise ValueError(f"{code}: duplicate UNITID {uid}")
                seen.add(uid)
                yield uid, {k: line[i].strip() for k, i in indices.items()}
            if seen != COLLEGES.keys():
                raise ValueError(f"{code}: missing UNITIDs {sorted(COLLEGES.keys() - seen)}")


def number(value):
    if value in ("", ".", "-1", "-2", "-3"):
        return None
    n = int(value)
    if n < 0:
        raise ValueError(f"Unexpected negative value {n}")
    return n


def admissions(row):
    applicants, admitted = number(row["APPLCN"]), number(row["ADMSSN"])
    if applicants is not None and admitted is not None and admitted > applicants:
        raise ValueError("Admitted exceeds applicants")
    rate = round(100 * admitted / applicants, 3) if applicants and admitted is not None else None
    result = dict(applicants=applicants, admitted=admitted, acceptance_rate_pct=rate)
    for key, field, minimum, maximum in [
        ("SATVR", "sat_reading", 200, 800), ("SATMT", "sat_math", 200, 800),
        ("ACTCM", "act", 1, 36),
    ]:
        low, high = (number(row[key + p]) for p in ("25", "75"))
        if any(n is not None and not minimum <= n <= maximum for n in (low, high)):
            raise ValueError(f"Invalid {key} percentile")
        if low is not None and high is not None and low > high:
            raise ValueError(f"Reversed {key} percentiles")
        result[field + "_25"], result[field + "_75"] = low, high
    return result


def prepare(folder):
    """Validate all four surveys before opening a write transaction."""
    batch = {
        "colleges": [],
        "majors": [dict(cip_code=k, name=v) for k, v in MAJORS.items()],
        "college_admissions": [],
        "college_costs": [],
        "college_majors": [],
    }
    for uid, r in rows(folder, "HD2023"):
        if r["INSTNM"] != COLLEGES[uid]:
            raise ValueError(f"Unexpected institution name for {uid}: {r['INSTNM']}")
        batch["colleges"].append(dict(
            unit_id=uid, name=r["INSTNM"], city=r["CITY"], state=r["STABBR"],
            control=number(r["CONTROL"]), locale=number(r["LOCALE"]), website=r["WEBADDR"],
            directory_year=YEAR, source_url=url("HD2023"),
        ))
    for uid, r in rows(folder, "ADM2023"):
        batch["college_admissions"].append(dict(
            unit_id=uid, year=YEAR, source_url=url("ADM2023"), **admissions(r),
        ))
    for uid, r in rows(folder, "IC2023_AY"):
        batch["college_costs"].append(dict(
            unit_id=uid, year=YEAR, source_url=url("IC2023_AY"),
            in_state_tuition=number(r["TUITION2"]), out_state_tuition=number(r["TUITION3"]),
            in_state_fees=number(r["FEE2"]), out_state_fees=number(r["FEE3"]),
            room_board=number(r["CHG5AY3"]),
        ))
    seen = set()
    for uid, r in rows(folder, "C2023_A"):
        cip = r["CIPCODE"]
        if r["AWLEVEL"] != "5" or r["MAJORNUM"] != "1" or cip not in MAJORS:
            continue
        if (uid, cip) in seen:
            raise ValueError(f"Duplicate completion record: {uid} {cip}")
        seen.add((uid, cip))
        batch["college_majors"].append(dict(
            unit_id=uid, year=YEAR, source_url=url("C2023_A"), cip_code=cip,
            degrees_awarded=number(r["CTOTALT"]),
        ))
    if {uid for uid, _ in seen} != COLLEGES.keys():
        raise ValueError("Expected bachelor's completions coverage at every pilot school")
    return batch
