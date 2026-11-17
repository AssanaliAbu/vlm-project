"""qid -> image key map for the P1 cluster bootstrap (notes/decisions.md, "2026-11-17 16:35 UTC: P1
statistics amended"). CPU only, no image decoding: the image column is read with decode=False.
Key = the dataset's own image / document identifier where one exists (DocVQA: `docId`; InfographicVQA:
`image_url`, else `image_local_name`), else the md5 of the stored image bytes. The md5 of the bytes is
recorded for every question as well, and both distinct counts are reported.
Usage: python scripts/60_image_keys.py OUT.json
"""
import hashlib, json, os, sys

from datasets import Image, load_dataset

OUT = sys.argv[1]
ID_FIELDS = {"DocVQA": ["docId"], "InfographicVQA": ["image_url", "image_local_name"]}
NVAL = {"InfographicVQA": 2801, "DocVQA": 5349}
res = {"procedure": __doc__.strip(), "sets": {}}
for ds in ("InfographicVQA", "DocVQA"):
    d = load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True).cast_column("image", Image(decode=False))
    feats = list(d.features)
    field = next((f for f in ID_FIELDS[ds] if f in feats), None)
    rows = []
    for j, ex in enumerate(d):
        b = ex["image"]["bytes"]
        md5 = hashlib.md5(b).hexdigest() if b is not None else None
        rows.append({"j": j, "qid": str(ex["questionId"]), "id": None if field is None else str(ex[field]), "md5": md5})
    assert len(rows) == NVAL[ds], (ds, len(rows))
    key_kind = "id:" + field if field and all(r["id"] not in (None, "", "None") for r in rows) else "md5"
    for r in rows:
        r["key"] = r["id"] if key_kind.startswith("id") else r["md5"]
    # consistency of the id field with the bytes: an id should map to one md5 and vice versa
    id2md5, md52id = {}, {}
    for r in rows:
        id2md5.setdefault(r["id"], set()).add(r["md5"]); md52id.setdefault(r["md5"], set()).add(r["id"])
    res["sets"][ds] = {"features": feats, "key": key_kind, "questions": len(rows), "distinct_keys": len({r["key"] for r in rows}),
                       "distinct_md5": len({r["md5"] for r in rows}), "distinct_id": len({r["id"] for r in rows}),
                       "ids_with_several_md5": sum(len(v) > 1 for v in id2md5.values()),
                       "md5_with_several_ids": sum(len(v) > 1 for v in md52id.values()),
                       "qid_unique": len({r["qid"] for r in rows}) == len(rows),
                       "rows": rows}
    print(ds, {k: v for k, v in res["sets"][ds].items() if k != "rows"}, flush=True)
json.dump(res, open(OUT, "w"))
print("DONE", OUT, hashlib.sha256(open(OUT, "rb").read()).hexdigest(), flush=True)
os._exit(0)
