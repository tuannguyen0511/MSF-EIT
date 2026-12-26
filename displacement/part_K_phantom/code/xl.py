"""Reads the sheets of an .xlsx workbook with the standard library. read(path) -> {sheet: list of rows (lists)}."""
import zipfile, re; import xml.etree.ElementTree as ET
N = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"; RI = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
def col(r): n = 0; m = re.match("[A-Z]+", r)[0]; n = 0; [n := n * 26 + ord(c) - 64 for c in m]; return n - 1
def read(p):
    z = zipfile.ZipFile(p); X = lambda f: ET.fromstring(z.read(f)); ss = ["".join(t.text or "" for t in s.iter(N + "t")) for s in X("xl/sharedStrings.xml")] if "xl/sharedStrings.xml" in z.namelist() else []
    rel = {r.get("Id"): r.get("Target") for r in X("xl/_rels/workbook.xml.rels")}; out = {}
    for s in X("xl/workbook.xml").iter(N + "sheet"):
        t = rel[s.get(RI)]; R = []
        for r in X(t.lstrip("/") if t.startswith("/") else "xl/" + t).iter(N + "row"):
            v = {}
            for c in r.iter(N + "c"):
                e = c.find(N + "v")
                if c.get("t") == "inlineStr": v[col(c.get("r"))] = "".join(x.text or "" for x in c.iter(N + "t"))
                elif e is not None: v[col(c.get("r"))] = ss[int(e.text)] if c.get("t") == "s" else (e.text if c.get("t") in ("str", "e") else float(e.text))
            i = int(r.get("r")) - 1
            while len(R) < i: R.append([])
            R.append([v.get(k) for k in range(max(v) + 1)] if v else [])
        out[s.get("name")] = R
    return out
