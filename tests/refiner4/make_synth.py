"""Synthetic mix + split for the refiner run 4 CPU tests (layout of scripts/43 / scripts/88 outputs, tiny)."""
import hashlib, json, os, random, sys

from PIL import Image

SRC = ("infographic_vqa", "docvqa", "chartqa", "textvqa")


def build(root, n_train=40, n_val=8, long_at=(5,)):
    mix, split = os.path.join(root, "mix"), os.path.join(root, "split")
    os.makedirs(os.path.join(mix, "images"), exist_ok=True); os.makedirs(split, exist_ok=True)
    rng = random.Random(0)
    lines = []
    for i in range(n_train + n_val):
        im = Image.new("RGB", (64, 48), (rng.randrange(256), rng.randrange(256), rng.randrange(256)))
        for _ in range(6):
            x, y = rng.randrange(60), rng.randrange(44)
            for dx in range(4):
                for dy in range(4): im.putpixel((x + dx, y + dy), (rng.randrange(256), rng.randrange(256), rng.randrange(256)))
        name = f"images/{i:05d}.png"; im.save(os.path.join(mix, name))
        ans = "x" * 40 if i in long_at else rng.choice(["yes", "no", "12", "blue", "2019"])
        lines.append(json.dumps({"idx": i, "image": name, "question": f"what is {i}?", "answer": ans, "source": SRC[i % 4],
                                 "dhash": f"{i:064x}"}))
    blob = ("\n".join(lines) + "\n").encode()
    open(os.path.join(mix, "manifest.jsonl"), "wb").write(blob)
    msha = hashlib.sha256(blob).hexdigest()
    json.dump({"manifest_sha256": msha, "eval_hashes": 0}, open(os.path.join(mix, "dedup_report.json"), "w"))
    tr = b"".join(l.encode() + b"\n" for l in lines[:n_train]); va = b"".join(l.encode() + b"\n" for l in lines[n_train:])
    open(os.path.join(split, "train.jsonl"), "wb").write(tr); open(os.path.join(split, "val.jsonl"), "wb").write(va)
    json.dump({"manifest_sha256": msha, "train_sha256": hashlib.sha256(tr).hexdigest(), "val_sha256": hashlib.sha256(va).hexdigest(),
               "train_rows": n_train, "val_rows": n_val}, open(os.path.join(split, "split_report.json"), "w"))
    return mix, split


if __name__ == "__main__":
    print(build(sys.argv[1]))
