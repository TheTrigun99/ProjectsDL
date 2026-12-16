"""Camera metadata of the 5000 MIT-Adobe FiveK DNGs, without downloading them.

A DNG is a TIFF file: an 8-byte header points to IFD0, a table of 12-byte
entries (tag, type, count, value-or-offset). IFD0 points to the EXIF IFD
(tag 0x8769) and to the SubIFDs (tag 0x014A), one of which holds the raw
mosaic. All of these tables, and the values they reference, sit in the first
~150 kB of the file; the pixels come after. The CSAIL server honours HTTP
Range requests, so we read only those bytes: ~4 requests and ~90 kB per image,
450 MB for the whole dataset instead of 49 GB (~10 min with 12 threads).

Why not trust the "EXIF" column of the FiveK web page: its "mm" value is
FocalLengthIn35mmFilm, not the real focal length, and it is missing whenever
the camera did not write that tag (every Canon, i.e. 2/3 of the dataset).
The real FocalLength is in the DNG for 4889/5000 images; the other 111 were
shot with manual lenses (Leica M8, non-CPU Nikkors) and have none at all.

Usage:
    python fivek_exif.py --out fivek_camera.json
"""
import argparse
import json
import math
import re
import struct
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://data.csail.mit.edu/graphics/fivek/"
DNG_URL = BASE_URL + "img/dng/{}.dng"

# ------------------------------------------------------------- remote reads
_local = threading.local()


def _session():
    """One keep-alive session per thread: saves a TLS handshake per request."""
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        retry = Retry(total=6, backoff_factor=1.0, allowed_methods=["GET"],
                      status_forcelist=[429, 500, 502, 503, 504])
        s.mount("https://", HTTPAdapter(max_retries=retry))
        _local.session = s
    return s


class RemoteFile:
    """Random access to a remote file through HTTP Range requests.

    Every read is served from the segments already fetched; a miss fetches
    at least `chunk` bytes starting at the requested offset."""

    def __init__(self, url, first=65536, chunk=8192):
        self.url, self.chunk = url, chunk
        self.segments, self.n_requests, self.n_bytes = [], 0, 0
        self._fetch(0, first)

    def _fetch(self, start, n):
        r = _session().get(self.url, headers={"Range": f"bytes={start}-{start + n - 1}"},
                           timeout=60, stream=True)
        if r.status_code != 206:  # a 200 would stream the whole file: refuse
            r.close()
            raise IOError(f"HTTP {r.status_code}, Range not honoured")
        data = r.content
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.segments.append((start, data))
        self.n_requests += 1
        self.n_bytes += len(data)
        return data

    def read(self, off, n):
        for start, data in self.segments:
            if start <= off and off + n <= start + len(data):
                return data[off - start:off - start + n]
        return self._fetch(off, max(n, self.chunk))[:n]


# --------------------------------------------------------------- TIFF / IFD
TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
TYPE_FMT = {3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I"}


def read_ifd(f, off, en):
    """{tag: (type, count, 4 raw bytes)} and the offset of the next IFD."""
    n, = struct.unpack(en + "H", f.read(off, 2))
    raw = f.read(off + 2, 12 * n + 4)
    entries = {}
    for k in range(n):
        tag, typ, cnt, val = struct.unpack(en + "HHI4s", raw[12 * k:12 * k + 12])
        entries[tag] = (typ, cnt, val)
    nxt, = struct.unpack(en + "I", raw[12 * n:12 * n + 4])
    return entries, nxt


def value(f, en, ifd, tag):
    """Decoded value of `tag`: str, bytes, or a list of numbers (None if absent).
    The value is inline when it fits in 4 bytes, otherwise at an offset."""
    if tag not in ifd:
        return None
    typ, cnt, val = ifd[tag]
    size = TYPE_SIZE.get(typ, 1) * cnt
    data = val[:size] if size <= 4 else f.read(struct.unpack(en + "I", val)[0], size)
    if typ == 2:                                     # ASCII
        return data.split(b"\0", 1)[0].decode("latin-1").strip() or None
    if typ in (1, 7):                                # BYTE / UNDEFINED
        return data
    if typ in (5, 10):                               # (signed) RATIONAL
        p = struct.unpack(en + ("I" if typ == 5 else "i") * (2 * cnt), data)
        return [a / b if b else None for a, b in zip(p[::2], p[1::2])]
    return list(struct.unpack(en + TYPE_FMT[typ] * cnt, data))


def first(v):
    return v[0] if isinstance(v, list) and v else None


# IFD0 (DNG spec 1.4, ch. 4) ----------------------------------------------
T_MAKE, T_MODEL, T_ORIENT, T_XMP, T_EXIF, T_SUBIFDS = 0x010F, 0x0110, 0x0112, 0x02BC, 0x8769, 0x014A
T_NEWSUBFILE = 0x00FE
T_UNIQUE_MODEL, T_DNG_VERSION, T_LENS_INFO = 0xC614, 0xC612, 0xC630
COLOR_TAGS = {"color_matrix1": 0xC621, "color_matrix2": 0xC622,
              "camera_calibration1": 0xC623, "camera_calibration2": 0xC624,
              "analog_balance": 0xC627, "as_shot_neutral": 0xC628, "as_shot_white_xy": 0xC629,
              "calibration_illuminant1": 0xC65A, "calibration_illuminant2": 0xC65B,
              "baseline_exposure": 0xC62A}
# EXIF IFD ----------------------------------------------------------------
EXIF_TAGS = {"exposure_time": 0x829A, "f_number": 0x829D, "iso": 0x8827,
             "exposure_bias": 0x9204, "max_aperture_apex": 0x9205, "flash": 0x9209, "focal_length_mm": 0x920A, "focal_length_35mm": 0xA405,
             "focal_plane_x_res": 0xA20E, "focal_plane_y_res": 0xA20F,
             "focal_plane_res_unit": 0xA210}
T_DATETIME, T_LENS_MODEL = 0x9003, 0xA434
# raw SubIFD --------------------------------------------------------------
RAW_TAGS = {"width": 0x0100, "height": 0x0101, "bits_per_sample": 0x0102,
            "compression": 0x0103, "samples_per_pixel": 0x0115,
            "default_crop_origin": 0xC61F, "default_crop_size": 0xC620,
            "default_scale": 0xC61E, "active_area": 0xC68D,
            "black_level": 0xC61A, "white_level": 0xC61D}
T_PHOTOMETRIC, T_CFA_DIM, T_CFA_PATTERN = 0x0106, 0x828D, 0x828E
PHOTOMETRIC = {32803: "CFA", 34892: "LinearRaw", 2: "RGB"}
CFA_COLORS = "RGBCMYW"


def _xmp_field(xmp, name):
    """aux:Lens="..." or <aux:Lens>...</aux:Lens> in the embedded XMP packet."""
    m = re.search(rf'{name}="([^"]*)"', xmp) or re.search(rf"<{name}>([^<]*)</{name}>", xmp)
    return m.group(1).strip() if m else None


def _scalar_or_list(v):
    if isinstance(v, list):
        return v[0] if len(v) == 1 else v
    return v


def extract(name):
    """Raw metadata of one FiveK image, read remotely."""
    f = RemoteFile(DNG_URL.format(urllib.parse.quote(name)))
    head = f.read(0, 8)
    en = {b"II": "<", b"MM": ">"}[head[:2]]
    ifd0, _ = read_ifd(f, struct.unpack(en + "I", head[4:8])[0], en)

    rec = {"make": value(f, en, ifd0, T_MAKE), "model": value(f, en, ifd0, T_MODEL),
           "unique_camera_model": value(f, en, ifd0, T_UNIQUE_MODEL),
           "orientation": first(value(f, en, ifd0, T_ORIENT))}
    dng_version = value(f, en, ifd0, T_DNG_VERSION)
    rec["dng_version"] = ".".join(map(str, dng_version)) if dng_version else None

    # lens: EXIF LensModel if any, else the name Adobe wrote into the XMP
    xmp = value(f, en, ifd0, T_XMP)
    xmp = xmp.decode("utf-8", "replace") if isinstance(xmp, bytes) else ""
    rec["lens_info"] = value(f, en, ifd0, T_LENS_INFO)    # [f_min, f_max, N_min@f_min, N_min@f_max]

    exif = {}
    if T_EXIF in ifd0:
        exif, _ = read_ifd(f, first(value(f, en, ifd0, T_EXIF)), en)
    for key, tag in EXIF_TAGS.items():
        rec[key] = _scalar_or_list(value(f, en, exif, tag))
    rec["datetime_original"] = value(f, en, exif, T_DATETIME)
    rec["lens"] = value(f, en, exif, T_LENS_MODEL) or _xmp_field(xmp, "aux:Lens")

    # raw image = the IFD whose NewSubFileType is 0 (IFD0 is usually a preview)
    raw_ifd = ifd0 if first(value(f, en, ifd0, T_NEWSUBFILE)) == 0 else None
    for off in value(f, en, ifd0, T_SUBIFDS) or []:
        if raw_ifd is not None:
            break
        sub, _ = read_ifd(f, off, en)
        if first(value(f, en, sub, T_NEWSUBFILE)) == 0:
            raw_ifd = sub
    raw = {}
    if raw_ifd is not None:
        for key, tag in RAW_TAGS.items():
            raw[key] = _scalar_or_list(value(f, en, raw_ifd, tag))
        photometric = first(value(f, en, raw_ifd, T_PHOTOMETRIC))
        raw["photometric"] = PHOTOMETRIC.get(photometric, photometric)
        pattern = value(f, en, raw_ifd, T_CFA_PATTERN)
        if pattern:
            raw["cfa_pattern"] = "".join(CFA_COLORS[c] if c < len(CFA_COLORS) else "?" for c in pattern)
            raw["cfa_repeat_dim"] = value(f, en, raw_ifd, T_CFA_DIM)
    rec["raw"] = raw
    rec["color"] = {key: _scalar_or_list(value(f, en, ifd0, tag)) for key, tag in COLOR_TAGS.items()}

    rec["file_size"] = f.size
    rec["_fetch"] = {"requests": f.n_requests, "bytes": f.n_bytes}
    return rec


# ------------------------------------------------------------ sensor & FOV
# EXIF has no "sensor size" tag. Two tags imply it, and neither is reliable:
#   FocalLengthIn35mmFilm  -> crop factor = f35 / f   (Nikon, Sony, Fuji only)
#   FocalPlaneXResolution  -> pixels per unit length  (Canon, but wrong on the
#                             PowerShots and on some 1D bodies)
# So the sensor comes from manufacturer specs, keyed by DNG UniqueCameraModel:
# (width_mm, height_mm, width_px, height_px) of the full-resolution image.
# What we use is the pixel pitch width_mm / width_px: it stays right when the
# camera saved a crop (DX mode on a D700, 3:2 mode on the 16:9 D-LUX 3).
# Bodies with usable EXIF were cross-checked against it over the 5000 images
# (agreement within 0-4 %); compacts against their lens' 35 mm-equivalent range.
SENSORS = {
    # full frame (36 x 24)
    "Canon EOS 5D": (35.8, 23.9, 4368, 2912),
    "Canon EOS 5D Mark II": (36.0, 24.0, 5616, 3744),
    "Canon EOS-1Ds Mark II": (36.0, 24.0, 4992, 3328),
    "Nikon D700": (36.0, 23.9, 4256, 2832),
    "Sony DSLR-A900": (35.9, 24.0, 6048, 4032),
    # APS-H (crop ~1.3)
    "Canon EOS-1D Mark II": (28.7, 19.1, 3504, 2336),
    "Canon EOS-1D Mark II N": (28.7, 19.1, 3504, 2336),
    "Canon EOS-1D Mark III": (28.1, 18.7, 3888, 2592),
    "Kodak DCS460": (27.5, 18.3, 3060, 2036),
    "Leica M8": (27.0, 18.0, 3936, 2630),
    # APS-C (crop 1.5-1.6)
    "Canon EOS D30": (22.7, 15.1, 2160, 1440),
    "Canon EOS D60": (22.7, 15.1, 3072, 2048),
    "Canon EOS 10D": (22.7, 15.1, 3072, 2048),
    "Canon EOS 300D": (22.7, 15.1, 3072, 2048),
    "Canon EOS 20D": (22.5, 15.0, 3504, 2336),
    "Canon EOS 30D": (22.5, 15.0, 3504, 2336),
    "Canon EOS 350D": (22.2, 14.8, 3456, 2304),
    "Canon EOS 400D": (22.2, 14.8, 3888, 2592),
    "Canon EOS 40D": (22.2, 14.8, 3888, 2592),
    "Canon EOS 450D": (22.2, 14.8, 4272, 2848),
    "Fujifilm FinePix S2Pro": (23.3, 15.6, 3024, 2016),
    "Nikon D2H": (23.3, 15.5, 2464, 1632),
    "Nikon D70": (23.7, 15.6, 3008, 2000),
    "Nikon D70s": (23.7, 15.6, 3008, 2000),
    "Nikon D100": (23.7, 15.6, 3008, 2000),
    "Nikon D40X": (23.6, 15.8, 3872, 2592),
    "Nikon D80": (23.6, 15.8, 3872, 2592),
    "Nikon D200": (23.6, 15.8, 3872, 2592),
    "Nikon D300": (23.6, 15.8, 4288, 2848),
    # compacts (1/1.8" - 1/1.65")
    "Canon PowerShot S70": (7.18, 5.32, 3072, 2304),
    "Canon PowerShot G9": (7.44, 5.58, 4000, 3000),
    "Canon PowerShot G10": (7.44, 5.58, 4416, 3312),
    "Leica D-LUX 3": (8.32, 4.68, 4224, 2376),          # 16:9 sensor
    "Nikon E990": (7.18, 5.32, 2048, 1536),
    "Fujifilm FinePix F700": (7.6, 5.7, 2048, 1539),    # SuperCCD, size after DefaultScale
}
FULL_FRAME_DIAG = math.hypot(36.0, 24.0)                 # 43.27 mm
UNIT_MM = {2: 25.4, 3: 10.0, 4: 1.0, 5: 1e-3}             # FocalPlaneResolutionUnit


def sensor_format(crop):
    if crop < 1.15:
        return "full_frame"
    if crop < 1.45:
        return "aps_h"
    if crop < 1.75:
        return "aps_c"
    return "compact"


def image_size(rec):
    """(long, short) side in pixels of the developed image: DefaultCropSize
    times DefaultScale (non-square pixels of the Fuji SuperCCD)."""
    raw = rec["raw"]
    w, h = raw["default_crop_size"]
    sx, sy = raw.get("default_scale") or (1.0, 1.0)
    w, h = w * sx, h * sy
    return max(w, h), min(w, h)


def camera_key(rec):
    """SENSORS key: the UniqueCameraModel Adobe wrote, a few renamed. The E990
    file is an 8-bit TIFF wrapped in a DNG, its UniqueCameraModel is "TIFF"."""
    key = rec["unique_camera_model"]
    if not key or key == "TIFF":
        key = f"{rec['make']} {rec['model']}"
    return {"M8 Digital Camera": "Leica M8", "NIKON E990": "Nikon E990"}.get(key, key)


def derive(rec):
    """Add `sensor` and `fov` to a record from extract().

    Pinhole model focused at infinity: a sensor of width w seen through a
    focal length f covers 2 atan(w / 2f). In pixels, f_px = f / pitch, and
    the same formula holds with w in pixels."""
    long_px, short_px = image_size(rec)
    spec = SENSORS.get(camera_key(rec))
    f, f35 = rec["focal_length_mm"], rec["focal_length_35mm"]
    if spec:
        full_diag = math.hypot(spec[0], spec[1])
        if rec["raw"].get("photometric") == "LinearRaw":
            # already demosaiced and resampled (Canon sRAW, the E990 TIFF):
            # the image spans the whole sensor, whatever its pixel count
            pitch, source = spec[0] / long_px, "spec"
        else:                                            # mosaic: physical photosites
            pitch, source = spec[0] / spec[2], "spec"
    elif f and f35:                                      # unknown body: EXIF fallback
        full_diag = FULL_FRAME_DIAG * f / f35
        pitch, source = full_diag / math.hypot(long_px, short_px), "focal_length_35mm"
    else:
        rec["sensor"], rec["fov"] = None, None
        return rec

    w_mm, h_mm = long_px * pitch, short_px * pitch       # area actually recorded
    crop = FULL_FRAME_DIAG / math.hypot(w_mm, h_mm)
    rec["sensor"] = {"format": sensor_format(FULL_FRAME_DIAG / full_diag),
                     "width_mm": round(w_mm, 2), "height_mm": round(h_mm, 2),
                     "crop_factor": round(crop, 3), "pixel_pitch_um": round(pitch * 1e3, 3),
                     "source": source}
    if not f:                                            # e.g. manual lenses on the Leica M8
        rec["fov"] = None
        return rec
    f_px = f / pitch

    def angle(px):
        return round(math.degrees(2 * math.atan(px / (2 * f_px))), 2)

    rec["fov"] = {"focal_px": round(f_px, 1), "image_px": [round(long_px), round(short_px)],
                  "long_deg": angle(long_px), "short_deg": angle(short_px),
                  "diag_deg": angle(math.hypot(long_px, short_px)),
                  "focal_35mm_equiv": round(f * crop, 1)}
    return rec


# ------------------------------------------------------------ image list
def list_images(session=None):
    """The 5000 names, in the order of the FiveK web page."""
    html = (session or _session()).get(BASE_URL, timeout=120).text
    return list(dict.fromkeys(re.findall(r'img/dng/([^"]+)\.dng', html)))


def run(names, workers=12, done=None, on_progress=None):
    """Extract every name not already in `done`. Returns (records, errors)."""
    records, errors = dict(done or {}), {}
    todo = [n for n in names if n not in records]
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(extract, n): n for n in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            n = futures[fut]
            try:
                records[n] = fut.result()
            except Exception as exc:  # keep going, report at the end
                errors[n] = f"{type(exc).__name__}: {exc}"
            if on_progress:
                on_progress(k, len(todo))
    return records, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="fivek_camera.json")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="first N images only (test)")
    ap.add_argument("--names", nargs="*", help="explicit image names")
    args = ap.parse_args()

    names = args.names or list_images()
    if args.limit:
        names = names[:args.limit]
    out = Path(args.out)
    done = json.loads(out.read_text()) if out.exists() else {}
    done = {k: v for k, v in done.items() if k in names}

    t0 = time.time()

    def progress(k, n):
        if k % 100 == 0 or k == n:
            print(f"  {k}/{n}  {time.time() - t0:.0f}s", flush=True)

    records, errors = run(names, args.workers, done, progress)
    ordered = {n: derive(records[n]) for n in names if n in records}
    fetched = [r.pop("_fetch") for r in ordered.values() if "_fetch" in r]
    lines = (f" {json.dumps(n)}: {json.dumps(r)}" for n, r in ordered.items())  # one image per line
    out.write_text("{\n" + ",\n".join(lines) + "\n}\n")

    mb = sum(x["bytes"] for x in fetched) / 1e6
    print(f"{len(ordered)}/{len(names)} images -> {out}  ({len(fetched)} fetched now, "
          f"{sum(x['requests'] for x in fetched)} requests, {mb:.0f} MB read)")
    unknown = sorted({camera_key(r) for r in ordered.values() if camera_key(r) not in SENSORS})
    no_fov = [n for n, r in ordered.items() if r["fov"] is None]
    if unknown:
        print("  bodies missing from SENSORS (EXIF fallback):", unknown)
    print(f"  {len(no_fov)} images without FOV (no focal length or unknown sensor)")
    for n, e in errors.items():
        print(f"  FAILED {n}: {e}")


if __name__ == "__main__":
    main()
