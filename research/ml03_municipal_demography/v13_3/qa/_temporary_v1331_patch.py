"""Temporary self-verifying patch for ML-03 V13.3.1 publication."""
import csv, hashlib, io, json, pathlib, zipfile
from xml.etree import ElementTree as ET

BASE = pathlib.Path("research/ml03_municipal_demography/v13_3")
XLSX = BASE / "ML03_V13_3_1_HIERARCHY_SUPPLEMENT.xlsx"
IDX = BASE / "tables/article_table_index.json"
MNF = BASE / "run_manifest.json"
LEDGER = BASE / "qa/sha256sums.txt"
RECEIPT = BASE / "publication_receipt.json"
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
ET.register_namespace("", NS)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load_csv(name):
    with (BASE / "tables" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

sources = {
    "xl/worksheets/sheet1.xml": load_csv("hierarchical_typology_assignments.csv"),
    "xl/worksheets/sheet4.xml": load_csv("hierarchical_historical_states.csv"),
}
with zipfile.ZipFile(XLSX) as src:
    entries = [(item, src.read(item.filename)) for item in src.infolist()]
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as out:
    for info, payload in entries:
        if info.filename in sources:
            ids = [row["entity_id"] for row in sources[info.filename]]
            assert all(len(s) == 8 and s.isdigit() for s in ids)
            root = ET.fromstring(payload)
            rows = root.findall(".//{%s}sheetData/{%s}row" % (NS, NS))
            assert len(rows) == len(ids) + 1
            for n, value in enumerate(ids, 2):
                cells = [c for c in rows[n-1] if c.tag == "{%s}c" % NS and c.get("r") == "A%d" % n]
                assert len(cells) == 1
                cell = cells[0]
                v = cell.find("{%s}v" % NS)
                assert v is not None and int(v.text) == int(value)
                cell.remove(v)
                cell.set("t", "inlineStr")
                ET.SubElement(ET.SubElement(cell, "{%s}is" % NS), "{%s}t" % NS).text = value
            payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            print("REPAIRED", info.filename, len(ids), sum(v.startswith("0") for v in ids))
        out.writestr(info, payload)
XLSX.write_bytes(buf.getvalue())
with zipfile.ZipFile(XLSX) as z:
    assert z.testzip() is None

index = json.loads(IDX.read_text(encoding="utf-8"))
old_paths = {entry["path"] for entry in index}
for name, context in [
    ("v1331_inference_panel_regression_results.csv", "Панельные регрессии: интервалы и поправки Holm/FDR"),
    ("v1331_inference_hierarchical_within_type_regressions.csv", "Регрессии внутри иерархических типов: поправки Holm/FDR"),
    ("v1331_inference_within_type_regressions.csv", "Регрессии внутри типов: поправки Holm/FDR"),
]:
    rel = "tables/" + name
    if rel in old_paths:
        continue
    p = BASE / rel
    with p.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames
    assert rows and "p_holm" in columns and "q_fdr" in columns
    index.append({"path": rel, "bytes": p.stat().st_size, "sha256": digest(p),
                  "status": "READY_LOCAL", "context": context, "rows": len(rows),
                  "columns": columns, "source_commit": "f9bb22aa7f85ece8ffcdbfccd56eb819c35fbbc1",
                  "study_scope": "RETROSPECTIVE_INFERENTIAL_ASSOCIATION_NOT_CAUSAL"})
assert len(index) == 43
save_json(IDX, index)

manifest = json.loads(MNF.read_text(encoding="utf-8"))
assert len(manifest["files"]) == 72
assert sum("v1331_inference_" in f["path"] for f in manifest["files"]) == 3
for p in (XLSX, IDX):
    item = [f for f in manifest["files"] if f["path"] == str(p)]
    assert len(item) == 1
    item[0]["bytes"], item[0]["sha256"] = p.stat().st_size, digest(p)
save_json(MNF, manifest)

lines = LEDGER.read_text(encoding="utf-8").splitlines()
for p in (XLSX, IDX, MNF):
    matches = [i for i, line in enumerate(lines) if line.endswith("  " + str(p))]
    assert len(matches) == 1
    lines[matches[0]] = digest(p) + "  " + str(p)
LEDGER.write_text("\n".join(lines) + "\n", encoding="utf-8")

receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
assert receipt["status"] == "PUBLISHED_COMPLETE"
repo, tag = receipt.get("repo", "AntonDozhdikov/Demograf_sovetnik"), receipt["release_tag"]
for name in receipt["heavy_asset_links"]:
    receipt["heavy_asset_links"][name] = "https://github.com/" + repo + "/releases/download/" + tag + "/" + name
for p in (XLSX, IDX, MNF, LEDGER):
    key = str(p).split("/v13_3/", 1)[1]
    receipt["permanent_links"][key] = "https://github.com/" + repo + "/blob/main/" + str(p)
receipt["correction_status"] = "PUBLICATION_INTEGRITY_PATCHED"
receipt["correction_note"] = "Excel entity IDs restored as eight-character strings; 43 CSV tables indexed; release URLs fixed."
receipt["corrected_excel_sha256"] = digest(XLSX)
receipt["corrected_table_index_sha256"] = digest(IDX)
receipt["corrected_run_manifest_sha256"] = digest(MNF)
receipt["corrected_ledger_sha256"] = digest(LEDGER)
save_json(RECEIPT, receipt)

for row in index:
    path = BASE / row["path"]
    assert path.is_file() and digest(path) == row["sha256"] and path.stat().st_size == row["bytes"]
for row in manifest["files"]:
    path = pathlib.Path(row["path"])
    assert path.is_file() and digest(path) == row["sha256"], str(path)
for row in LEDGER.read_text(encoding="utf-8").splitlines():
    expected, rel = row.split("  ", 1)
    assert digest(pathlib.Path(rel)) == expected, rel
assert all("/releases/download/" + tag + "/" in url for url in receipt["heavy_asset_links"].values())
print("ML03_PATCH_PASS", len(index), len(manifest["files"]), flush=True)
