"""Image classifiers: datasets drawn here or downloaded, fitting pictures to any
input, training, and looking at predictions, mix-ups and feature maps, through
Python, MCP, the canvas API and the client."""
import asyncio
import gzip
import io
import struct
import tarfile

import pytest
import torch
from starlette.testclient import TestClient

from nndesigner import images
from nndesigner.client import App
from nndesigner.images import Adapter, ImageDataError
from nndesigner.lab import LabError, get_lab
from nndesigner.mcp_server import create_server
from nndesigner.store import Workspace
from nndesigner.templates import build_template
from nndesigner.web import add_web_routes

QUICK = {"dataset": "digits", "steps": 120, "batch_size": 64, "eval_every": 60, "device": "cpu"}
LENET = {"activation": "ReLU", "pooling": "MaxPool2d"}


def finish(lab, timeout=300):
    run = lab.run
    run.thread.join(timeout)
    assert not run.thread.is_alive(), "training did not finish in time"
    assert run.status == "done", run.error
    return run


def test_drawn_datasets_are_balanced_and_the_same_every_time():
    digits, shapes = images.load("digits"), images.load("shapes")
    assert tuple(digits.train_x.shape) == (12000, 1, 28, 28) and tuple(digits.val_x.shape) == (2000, 1, 28, 28)
    assert tuple(shapes.train_x.shape) == (10000, 3, 32, 32) and digits.train_x.dtype == torch.uint8
    for d in (digits, shapes):
        counts = torch.bincount(d.train_y, minlength=10)
        assert counts.min() > 0.9 * counts.max()
        assert 0 < d.mean < 1 and 0 < d.std < 1
    a = images._digits(50, torch.Generator().manual_seed(1))
    b = images._digits(50, torch.Generator().manual_seed(1))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert images.info("digits")["available"] and images.info("digits")["builtin"]


def _idx(data: bytes, dims: tuple) -> bytes:
    return gzip.compress(b"\0\0\x08" + bytes([len(dims)]) + struct.pack(f">{len(dims)}I", *dims) + data)


def test_downloaded_datasets_are_read_as_bytes(tmp_path, monkeypatch):
    """MNIST's IDX files and CIFAR-10's binary records, from a stand-in server
    (file:// URLs): downloaded once into the cache, checked, never unpickled."""
    monkeypatch.setenv("NNDESIGNER_DATA", str(tmp_path / "cache"))
    site = tmp_path / "site"
    site.mkdir()
    g = torch.Generator().manual_seed(0)
    train = torch.randint(0, 256, (30, 28, 28), dtype=torch.uint8, generator=g)
    test = torch.randint(0, 256, (10, 28, 28), dtype=torch.uint8, generator=g)
    files = {"train-images-idx3-ubyte.gz": _idx(train.numpy().tobytes(), (30, 28, 28)),
             "train-labels-idx1-ubyte.gz": _idx(bytes(i % 10 for i in range(30)), (30,)),
             "t10k-images-idx3-ubyte.gz": _idx(test.numpy().tobytes(), (10, 28, 28)),
             "t10k-labels-idx1-ubyte.gz": _idx(bytes(i % 10 for i in range(10)), (10,))}
    for name, data in files.items():
        (site / name).write_bytes(data)
    src = images.SOURCES["mnist"]
    fake = images.ImageSource(src.name, src.title, src.description, src.classes, src.shape, 30, 10, 1000,
                              tuple((f"file:///{(site / f).as_posix().lstrip('/')}", f) for _, f in src.files))
    monkeypatch.setitem(images.SOURCES, "mnist", fake)
    monkeypatch.setattr(images, "_CACHE", {})
    assert not images.available("mnist")
    said = []
    data = images.load("mnist", said.append)
    assert images.available("mnist") and any("downloading" in m for m in said)
    assert torch.equal(data.train_x[:, 0], train) and torch.equal(data.val_x[:, 0], test)
    assert data.train_y.tolist() == [i % 10 for i in range(30)]

    # CIFAR-10: 1 label byte + 3072 pixel bytes per record, in a tar.gz
    pics = torch.randint(0, 256, (6, 3, 32, 32), dtype=torch.uint8, generator=g)
    record = lambda i: bytes([i % 10]) + pics[i].numpy().tobytes()  # noqa: E731
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, rows in (("cifar-10-batches-bin/data_batch_1.bin", range(4)),
                           ("cifar-10-batches-bin/test_batch.bin", range(4, 6))):
            body = b"".join(record(i) for i in rows)
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    (tmp_path / "cache" / "cifar10").mkdir(parents=True)
    (tmp_path / "cache" / "cifar10" / "cifar-10-binary.tar.gz").write_bytes(buf.getvalue())
    tx, ty, vx, vy = images._read_cifar(tmp_path / "cache" / "cifar10" / "cifar-10-binary.tar.gz")
    assert torch.equal(tx, pics[:4]) and torch.equal(vx, pics[4:]) and ty.tolist() == [0, 1, 2, 3]

    (site / "bad.gz").write_bytes(gzip.compress(b"not an idx file"))
    with pytest.raises(ImageDataError, match="IDX"):
        images._read_idx(site / "bad.gz")


def test_any_picture_fits_any_classifier_input():
    gray = torch.randint(0, 256, (2, 1, 28, 28), dtype=torch.uint8)
    color = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    a = Adapter((1, 28, 28), (3, 32, 32), 0.5, 0.25)
    assert "repeated over 3 color channels" in a.note and "resized to 32x32" in a.note
    x = a(gray)
    assert x.shape == (2, 3, 32, 32) and torch.allclose(x[:, 0], x[:, 2])
    assert Adapter((1, 28, 28), (1, 28, 28), 0, 1).note == ""
    assert torch.allclose(Adapter((1, 28, 28), (1, 28, 28), 0.5, 0.25)(gray), (gray.float() / 255 - 0.5) / 0.25)
    flat = Adapter((3, 32, 32), (784,), 0, 1)
    assert flat(color).shape == (2, 784) and "turned gray" in flat.note and "flattened" in flat.note
    assert Adapter((1, 28, 28), (28, 28), 0, 1)(gray).shape == (2, 28, 28)
    with pytest.raises(ImageDataError, match="channels"):
        Adapter((1, 28, 28), (5, 28, 28), 0, 1)
    with pytest.raises(ImageDataError, match="not a picture"):
        Adapter((1, 28, 28), (50,), 0, 1)
    drawn = images.pixels_to_image([[0.0] * 56 for _ in range(56)], (3, 32, 32))
    assert drawn.shape == (3, 32, 32) and drawn.dtype == torch.uint8
    with pytest.raises(ImageDataError):
        images.pixels_to_image([[0.0, 1.0]], (1, 28, 28))


def test_a_classifier_trains_then_shows_what_it_gets_wrong_and_what_it_sees(tmp_path):
    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    ws.add_document("lenet", build_template("lenet5", LENET))
    stack = lab.stack("lenet")
    assert stack["lm"] is None and stack["image"] == {"input": "x", "output": "output", "shape": [1, 28, 28],
                                                      "classes": 10}
    assert stack["training"]["dataset"] == "digits" and "block_size" not in stack["training"]
    fits = {d["name"]: d for d in stack["image_datasets"]}
    assert fits["digits"]["fits"] and fits["digits"]["note"] == ""
    assert "turned gray" in fits["cifar10"]["note"]

    with pytest.raises(LabError, match="block_size"):  # a language-model setting
        lab.start("lenet", {**QUICK, "block_size": 16})
    with pytest.raises(LabError, match="no image dataset"):
        lab.start("lenet", {**QUICK, "dataset": "addition"})

    lab.start("lenet", QUICK)
    run = finish(lab)
    s = run.summary()
    assert s["kind"] == "image" and s["accuracy"] > 0.8 and s["images_per_sec"] > 0
    assert all("acc" in p for p in s["history"]) and sum("val_acc" in p for p in s["history"]) == 2
    meta = lab.weights_meta("lenet")
    assert meta["task"] == "image" and meta["classes"][3] == "3" and meta["val_acc"] == s["accuracy"]
    assert lab.stack("lenet")["weights"]["val_acc"] == s["accuracy"]

    ev = lab.evaluate_images("lenet")
    assert ev["trained"] and ev["images"] == 2000 and sum(map(sum, ev["confusion"])) == 2000
    assert ev["accuracy"] == pytest.approx(sum(ev["confusion"][i][i] for i in range(10)) / 2000)
    assert len(ev["gallery"]) == 36 and all(m["label"] != m["predicted"] for m in ev["mistakes"])
    probs = [m["prob"] for m in ev["mistakes"]]
    assert probs == sorted(probs, reverse=True) and "right" in ev["summary"]

    one = lab.classify("lenet", index=5)
    assert one["label"] == int(images.load("digits").val_y[5]) and sum(one["probs"]) == pytest.approx(1, abs=1e-3)
    one_label = one["label"]
    drawn = images.load("digits").val_x[5, 0].float().div(255).tolist()  # "drawn" the same picture
    mine = lab.classify("lenet", pixels=drawn)
    assert mine["index"] is None and mine["label"] is None and mine["predicted"] == one["predicted"]

    maps = lab.feature_maps("lenet", "c1", index=5)
    c = maps["calls"][0]
    assert maps["label"] == one_label and c["kind"] == "maps" and (c["channels"], c["h"], c["w"]) == (6, 28, 28)
    assert len(c["maps"]) == 6 and len(c["strongest"]) == 6
    assert maps["filters"]["in"] == 1 and maps["filters"]["k"] == [5, 5] and len(maps["filters"]["items"]) == 6
    assert lab.feature_maps("lenet", "a1")["filters"] is None  # not a conv
    flat = lab.feature_maps("lenet", "f5")["calls"][0]
    assert flat["kind"] == "vector" and flat["features"] == 120
    with pytest.raises(LabError, match="no layer"):
        lab.feature_maps("lenet", "nope")

    lab.start("lenet", {"steps": 20})  # continues from the saved weights
    run = finish(lab)
    assert "continuing from 120" in run.message or "saved weights after 140" in run.message
    assert lab.weights_meta("lenet")["steps"] == 140


def test_pictures_are_fitted_and_blocks_are_seen_inside(tmp_path):
    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    ws.add_document("res", build_template("resnet", None, "cifar-mini"))
    lab.start("res", {"dataset": "digits", "steps": 4, "batch_size": 8, "eval_every": 4, "device": "cpu"})
    run = finish(lab)
    assert "repeated over 3 color channels" in run.message or lab.weights_meta("res")["dataset"] == "digits"
    inner = lab.feature_maps("res", "add", block="Down32")
    assert inner["calls"][0]["channels"] == 32 and inner["calls"][0]["h"] == 16
    stem = lab.feature_maps("res", "conv1")
    assert stem["filters"]["in"] == 3 and len(stem["filters"]["items"]) == 16

    ws.add_document("five", build_template("cnn", {"num_classes": 5, "channels": [8], "hidden": 16}))
    with pytest.raises(LabError, match="num_classes"):
        lab.start("five", {"dataset": "shapes"})
    ws.add_document("odd", build_template("mlp", {"input_shape": [50]}))
    assert not next(d for d in lab.stack("odd")["image_datasets"] if d["name"] == "digits")["fits"]
    with pytest.raises(LabError, match="not a picture"):
        lab.start("odd", {"dataset": "digits"})


def test_image_tools_canvas_api_and_client(tmp_path):
    ws = Workspace(tmp_path)
    mcp = create_server(ws)
    add_web_routes(mcp, ws, "127.0.0.1", 8765)
    http = TestClient(mcp.streamable_http_app(host="127.0.0.1"), base_url="http://127.0.0.1:8765")
    call = lambda name, args: str(asyncio.run(mcp.call_tool(name, args)))  # noqa: E731
    ws.add_document("mlp", build_template("mlp"))

    listed = call("list_datasets", {})
    assert "images, for classifiers" in listed and "digits (drawn here)" in listed and "mnist" in listed
    done = call("train", {"dataset": "digits", "steps": 60, "eval_every": 30, "device": "cpu", "wait_seconds": 120})
    assert "done" in done and "validation accuracy" in done and "images/s" in done
    ev = call("evaluate", {})
    assert "validation images right" in ev and "confusion" in ev
    one = call("classify", {"index": 3})
    assert "true class" in one and "softmax" in one and "@" in one  # the picture, drawn in characters
    fm = call("feature_maps", {"node": "fc1"})
    assert "values from" in fm and "largest" in fm

    assert http.get("/api/graphs/mlp/stack").json()["image"]["classes"] == 10
    assert http.get("/api/images").json()["datasets"][0]["name"] == "digits"
    samples = http.get("/api/images/shapes/samples").json()
    assert len(samples["rows"]) == 10 and samples["rows"][0]["label"] == "circle" and len(samples["rows"][0]["images"]) == 8
    r = http.post("/api/graphs/mlp/classify", json={"pixels": [[0.0] * 28] * 28})
    assert r.status_code == 200 and r.json()["index"] is None
    assert http.post("/api/graphs/mlp/classify", json={"index": 99999}).status_code == 400
    assert http.post("/api/graphs/mlp/features", json={"node": "act1", "index": 1}).json()["calls"][0]["features"] == 128

    app = App("http://127.0.0.1:8765", http=http)
    g = app.graph("mlp")
    res = g.classify(index=2)
    assert res["image"].shape == (1, 28, 28) and res["probs"].shape == (10,)
    out = g.evaluate(limit=300)
    assert out["confusion"].shape == (10, 10) and int(out["confusion"].sum()) == 300
    assert out["mistakes"] == [] or out["mistakes"][0]["image"].dtype == torch.uint8
    f = g.feature_maps("act1", pixels=torch.zeros(28, 28))
    assert f["calls"][0]["maps"].shape == (128,) and f["index"] is None
    assert any(d["name"] == "cifar10" for d in app.image_datasets())
