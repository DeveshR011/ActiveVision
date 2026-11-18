"""The deployment inspector must take the research policy's path and reach its outcome, on a verified bundle only."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from activevision.deploy import bundle as bundles
from activevision.deploy import cli
from activevision.deploy import inspector as runtime
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate
from activevision.experiments import cad3_g4 as g4
from activevision.experiments import cad3_g5 as g5

BACKBONE = "mobilenetv3_small_tv"  # small, built without a download
CATEGORIES = ("Copper_Stator", "Iron_Stator")
R128 = {"classical:clahe": .06, "classical:unsharp": .05, "classical:bilateral": .08, "classical:default": .19}
R512 = {"classical:clahe": .9, "classical:unsharp": .7, "classical:bilateral": 1.2, "classical:default": 2.8}
PRICES = {"restoration": {**{f"{r}@{g3.LOOK}": p for r, p in R128.items()},
                          **{f"{r}@{g3.SECOND}": p for r, p in R512.items()},
                          **{f"{g5.LEARNED}@{s}": .5 for s in g3.SIZES}}, "second_pass": 1.1, "gate": .07}
REVIEW = {"threshold": .47, "target_risk": .085, "empirical_risk": .07, "risk_upper_bound": .08, "coverage": .7,
          "accepted": 7, "calibration_n": 10, "delta": .05}
TABLES = {
    "confirmed shape": {"blur": ["classical:unsharp", "none", .5], "clean": ["none", "none", .8],
                        "lowlight": [g5.LEARNED, "none", .5]},
    "always a second look": {"blur": ["classical:clahe", "same", 1.], "clean": ["none", "none", 1.],
                             "lowlight": [g5.LEARNED, "same", 1.]},
    "unrestored second look": {"blur": [g5.LEARNED, "none", 1.], "clean": ["classical:default", "none", 1.],
                               "lowlight": ["classical:bilateral", "same", .5]},
}


def _manifest(table, maps, shifts, envelope, authorised=True):
    return {"name": "test", "authorization": {"deployment_authorized": authorised, "status": "TEST", "checks": [],
                                              "holdout": {"sources": 0, "states": 0}, "scope": "test"},
            "categories": list(CATEGORIES), "backbone": BACKBONE, "look_px": g3.LOOK, "second_px": g3.SECOND,
            "table": table, "unseen": list(g5.UNSEEN),
            "learned": {"name": g5.LEARNED, "restorer": g5.SOURCE_LEARNED, "fusion_weight": g5.FUSION_WEIGHT,
                        "kappa": g5.KAPPA, "extra_pass_units": g5.EXTRA_PASS},
            "recalibration": maps, "fusion_shifts": shifts, "review_threshold": REVIEW, "prices": PRICES,
            "scope_envelope": envelope}


@pytest.fixture(scope="module")
def research(tmp_path_factory):
    """Random looks and a random restorer, 512 px sources, and the research ledger of every state."""
    import torch
    from PIL import Image
    from activevision.experiments import cad3_g3_restorer as restorer
    from activevision.models.classifier import BinaryClassifier
    root = tmp_path_factory.mktemp("research")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    looks = {}
    for c in CATEGORIES:
        for size in g3.SIZES:
            looks[c, size] = root / f"{c}_{size}.pt"
            torch.save({"state_dict": BinaryClassifier(BACKBONE, pretrained=False).state_dict(),
                        "calibration": {"temperature": 1.3, "threshold": .5}}, looks[c, size])
    net = restorer.Restorer(unshuffle=4, width=8)
    torch.save({"state_dict": net.state_dict(), "unshuffle": 4, "width": 8}, root / "restorer.pt")
    config = SimpleNamespace(backbone=BACKBONE, device="cpu")
    sources, frames = {}, []
    for c in CATEGORIES:
        sources[c] = []
        for i in range(4):
            path = root / f"{c}_{i}.png"
            smooth = np.kron(rng.integers(40, 216, (20, 20, 3)), np.ones((32, 32, 1)))
            Image.fromarray(np.clip(smooth + rng.normal(0, 12, smooth.shape), 0, 255).astype(np.uint8)).save(path)
            sources[c].append({"path": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "label": i % 2})
        loaded = {size: g3.load_look(looks[c, size], config) for size in g3.SIZES}
        frames.append(g4.score(loaded, net.eval(), g1.Restorers(), sources[c], c, "development", "cpu"))
    ledger = pd.concat(frames, ignore_index=True)
    model = gate.train_recogniser(pd.concat([ledger] * 10, ignore_index=True))
    # Copper's learned look is pushed far from 0.5 so it is never fused; Iron's stays unsure and always is.
    maps = {c: {f"{r}@{s}": float(rng.normal(0, .2)) for r in g3.RESTORATIONS for s in g3.SIZES} for c in CATEGORIES}
    maps["Copper_Stator"][f"{g5.SOURCE_LEARNED}@{g3.LOOK}"] = 3.
    shifts = {c: float(rng.normal(0, .2)) for c in CATEGORIES}
    return SimpleNamespace(root=root, looks=looks, sources=sources, ledger=ledger, model=model, maps=maps, shifts=shifts,
                           recogniser=bundles.recogniser_arrays(gate.FastRecogniser(model)))


def _bundle(research, output, table, **kwargs):
    return bundles.write(output, looks=research.looks, restorer=research.root / "restorer.pt",
                         recogniser=research.recogniser, **kwargs,
                         manifest=_manifest(table, research.maps, research.shifts,
                                            bundles.scope_envelope(research.ledger)))


@pytest.mark.parametrize("name", TABLES)
def test_the_inspector_takes_the_research_policys_path_and_reaches_its_outcome(research, tmp_path, name):
    table = TABLES[name]
    w = g5.prepare(research.ledger, research.maps, research.shifts)
    policy = g5.TablePolicy(research.model, {k: tuple(v) for k, v in table.items()}, PRICES["gate"])
    applied = policy.apply(w, PRICES).set_index("state_id")
    assert set(policy.keys(w)) == {"clean", "lowlight", "blur"}  # every table row is exercised
    inspector = runtime.Inspector(_bundle(research, tmp_path / "bundle", table), device="cpu")
    fused = []
    for c in CATEGORIES:
        for s in research.sources[c]:
            capture, digest = runtime.read_capture(s["path"])
            assert digest == s["source_sha256"]
            for axis, severity in g4.conditions(digest):
                d = inspector.inspect(g1.degraded(capture, digest, axis, severity), c)
                r = applied.loc[g1.state_id(digest, axis, severity)]
                assert (d.restoration, d.second_look) == (r.restoration, bool(r.reinspect))
                assert d.confidence == pytest.approx(r.final_conf, abs=1e-4)
                assert d.cost_units == pytest.approx(r.cost)
                assert (d.label == "anomalous") == (bool(r.final_correct) == bool(r.label))
                assert d.in_scope and d.automated == (1 - r.final_conf <= REVIEW["threshold"])
                assert d.verdict == (d.label.upper() if d.automated else "REVIEW")
                assert set(d.views) == {"capture", "first look"} | ({"second look"} if d.second_look else set())
                if d.restoration == g5.LEARNED:
                    fused.append((c, d.fused))
    assert {f for c, f in fused if c == "Copper_Stator"} == {False}
    assert {f for c, f in fused if c == "Iron_Stator"} == {True}


def test_the_bundled_recogniser_walks_the_same_trees_without_sklearn(research, tmp_path):
    np.savez(tmp_path / "recogniser.npz", **research.recogniser)
    rebuilt, x = runtime._recogniser(tmp_path / "recogniser.npz"), gate.matrix(research.ledger)
    assert [str(rebuilt.predict_one(row)) for row in x] == list(research.model.predict(x))


def test_a_bundle_is_written_once_and_loads_only_if_every_file_matches(research, tmp_path):
    table = TABLES["confirmed shape"]
    bundle = _bundle(research, tmp_path / "bundle", table)
    assert bundles.load(bundle.root).sha256 == bundle.sha256
    assert set(bundle.manifest["files"]) == {"restorer.pt", "recogniser.npz",
                                             *(f"looks/{c}_{s}.pt" for c in CATEGORIES for s in g3.SIZES)}
    with pytest.raises(FileExistsError):
        _bundle(research, bundle.root, table)
    (bundle.root / "extra.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="differ from the manifest"):
        bundles.load(bundle.root)
    (bundle.root / "extra.pt").unlink()
    with open(bundle.root / "restorer.pt", "ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="bundle file changed: restorer.pt"):
        bundles.load(bundle.root)
    with pytest.raises(FileNotFoundError):
        bundles.load(tmp_path / "missing")


def test_a_bundle_whose_policy_was_not_authorised_or_is_not_ours_does_not_load(research, tmp_path):
    bundle = _bundle(research, tmp_path / "bundle", TABLES["confirmed shape"])
    manifest = json.loads((bundle.root / bundles.MANIFEST).read_text())
    for change, message in (({"authorization": {"deployment_authorized": False}}, "not authorised"),
                            ({"schema": "something_else"}, "not an ActiveVision")):
        (bundle.root / bundles.MANIFEST).write_text(json.dumps({**manifest, **change}))
        with pytest.raises(ValueError, match=message):
            bundles.load(bundle.root)


def test_export_requires_the_gates_deployment_authorisation_under_the_same_seal():
    passed = {"seal_sha256": "s", "deployment_authorized": True, "research_authorized": True,
              "checks": [{"passed": True}]}
    bundles.require_authorisation(passed, "s")
    with pytest.raises(ValueError, match="different seal"):
        bundles.require_authorisation(passed, "another")
    for change in ({"deployment_authorized": False}, {"research_authorized": False}, {"checks": [{"passed": False}]}):
        with pytest.raises(ValueError, match="did not authorise deployment"):
            bundles.require_authorisation({**passed, **change}, "s")
    recorded = json.loads((g1.ROOT / "artifacts/cad3_g5_confirmation_result.json").read_text())
    seal = (g1.ROOT / "artifacts/cad3_g5_confirmation_seal.json").read_bytes().replace(b"\r\n", b"\n")
    bundles.require_authorisation(recorded, hashlib.sha256(seal).hexdigest())  # g5's record authorises its export


def test_the_inspector_refuses_inputs_outside_what_it_was_built_for(research, tmp_path):
    from PIL import Image
    inspector = runtime.Inspector(_bundle(research, tmp_path / "bundle", TABLES["confirmed shape"]), device="cpu")
    capture, digest = runtime.read_capture(research.sources["Copper_Stator"][0]["path"])
    with pytest.raises(ValueError, match="not in this bundle"):
        inspector.inspect(capture, "Aluminum_Pc")
    for wrong in (capture[:256, :256], capture.astype(np.float32), capture[:, :, 0]):
        with pytest.raises(ValueError, match="512 px uint8 RGB"):
            inspector.inspect(wrong, "Copper_Stator")
    Image.fromarray(capture[:300, :300]).save(tmp_path / "small.png")
    with pytest.raises(ValueError, match="never enlarged"):
        runtime.read_capture(tmp_path / "small.png")
    (tmp_path / "broken.png").write_text("not an image")
    for name in ("small.png", "broken.png"):  # the command line names the file and stops, without a traceback
        assert cli.main(["inspect", str(tmp_path / name), "--bundle", str(inspector.bundle.root), "--category",
                         "Copper_Stator", "--device", "cpu"]) == 2
    inspector.warm_up()
    assert inspector.inspect(capture, "Copper_Stator").to_dict()["verdict"] in ("NORMAL", "ANOMALOUS", "REVIEW")
    for axis, severity in (("noise", 4), ("blur", 2), ("lowlight", 6)):
        with pytest.raises(ValueError, match="only low light and blur"):
            runtime.simulate(capture, digest, axis, severity)
    assert np.array_equal(runtime.simulate(capture, digest, "blur", 4), g1.degraded(capture, digest, "blur", 4))


def test_a_capture_unlike_the_training_states_goes_to_a_person_whatever_the_policy_says(research, tmp_path):
    inspector = runtime.Inspector(_bundle(research, tmp_path / "bundle", TABLES["confirmed shape"]), device="cpu")
    envelope = inspector.bundle.manifest["scope_envelope"]
    x = gate.matrix(research.ledger)
    assert set(envelope) == set(gate.STATISTICS)
    for i, name in enumerate(gate.STATISTICS):  # the training range, widened by a tenth of itself on each side
        low, high = x[:, i].min(), x[:, i].max()
        assert envelope[name] == pytest.approx([low - .1 * (high - low), high + .1 * (high - low)])
    static = np.random.default_rng(1).integers(0, 256, (g3.SECOND, g3.SECOND, 3), dtype=np.uint8)
    d = inspector.inspect(static, "Copper_Stator")
    assert not d.in_scope and not d.automated and d.verdict == "REVIEW"
    assert any(step.startswith("Outside the measured scope (") and "v2_noise" in step for step in d.steps)
    assert d.to_dict()["in_scope"] is False


def test_a_folder_naming_another_category_is_reported_as_a_hint(tmp_path):
    known = ["Copper_Stator", "Iron_Stator"]
    assert runtime.category_hint(tmp_path / "Iron_Stator" / "test" / "a.png", known, "Copper_Stator") == "Iron_Stator"
    assert runtime.category_hint(tmp_path / "Iron_Stator" / "a.png", known, "Iron_Stator") is None
    assert runtime.category_hint(tmp_path / "parts" / "a.png", known, "Copper_Stator") is None
    assert runtime.category_hint(tmp_path / "Copper_Stator" / "Iron_Stator" / "a.png", known, "Copper_Stator") is None


def test_the_command_line_inspects_a_folder_and_writes_the_csv_and_the_audit_log(research, tmp_path, capsys):
    import shutil
    bundle = _bundle(research, tmp_path / "bundle", TABLES["confirmed shape"])
    folder = tmp_path / "parts"
    folder.mkdir()
    for s in research.sources["Iron_Stator"][:2]:
        shutil.copy(s["path"], folder)
    (folder / "notes.txt").write_text("not an image")
    arguments = ["inspect", str(folder), "--bundle", str(bundle.root), "--category", "Iron_Stator", "--device", "cpu",
                 "--simulate", "lowlight:4", "--csv", str(tmp_path / "out.csv"), "--audit", str(tmp_path / "audit.jsonl")]
    assert cli.main(arguments) == 0
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    table = pd.read_csv(tmp_path / "out.csv")
    audit = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert len(printed) == len(table) == len(audit) == 2
    assert list(table.verdict) == [p["verdict"] for p in printed] == [a["verdict"] for a in audit]
    assert {a["bundle_sha256"] for a in audit} == {bundle.sha256} and {a["simulated"] for a in audit} == {"lowlight:4"}
    assert all(len(a["image_sha256"]) == 64 and a["steps"] for a in audit) and "steps" not in table
    assert all(a["in_scope"] and a["category_hint"] is None for a in audit)
    wrong = tmp_path / "Copper_Stator"
    shutil.copytree(folder, wrong)
    capsys.readouterr()
    assert cli.main(["inspect", str(wrong), "--bundle", str(bundle.root), "--category", "Iron_Stator",
                     "--device", "cpu"]) == 0
    assert capsys.readouterr().err.count("is in a folder named Copper_Stator, but was inspected as Iron_Stator") == 2
    assert cli.main(arguments) == 0  # the audit log is appended to, never rewritten
    assert len((tmp_path / "audit.jsonl").read_text().splitlines()) == 4
    assert cli.main(["verify", "--bundle", str(bundle.root)]) == 0
    assert json.loads(capsys.readouterr().out.split("\n", 2)[2])["bundle_sha256"] == bundle.sha256
    assert cli.parse_simulation(None) is None and cli.parse_simulation("blur:3") == ("blur", 3)


def test_the_application_self_test_inspects_every_categorys_sample_without_a_window(research, tmp_path):
    samples = {c: {f"{'anomalous' if s['label'] else 'normal'}_{s['source_sha256'][:8]}.png": s["path"]
                   for s in research.sources[c][:2]} for c in CATEGORIES}
    gui = pytest.importorskip("activevision.deploy.gui", reason="needs tkinter", exc_type=ImportError)
    bundle = _bundle(research, tmp_path / "bundle", TABLES["confirmed shape"], samples=samples)
    assert [p.name.split("_")[0] for p in bundle.samples("Iron_Stator")] == ["anomalous", "normal"]
    assert gui.main(["--bundle", str(bundle.root), "--self-test", str(tmp_path / "self_test.json")]) == 0
    report = json.loads((tmp_path / "self_test.json").read_text())
    assert report["bundle_sha256"] == bundle.sha256 and len(report["decisions"]) == len(CATEGORIES) * 3
    assert {d["simulated"] for d in report["decisions"]} == {None, "lowlight:4", "blur:4"}
    assert gui.truth_of("x/normal_ab12.png") == "normal" and gui.truth_of("anomalous_9.png") == "anomalous"
    assert gui.truth_of("part_0001.png") is None


def test_the_torch_free_copies_compute_exactly_what_the_research_helpers_do(research, tmp_path):
    import torch
    from activevision import artifacts
    from activevision.data.mvtec import IMAGENET_MEAN, IMAGENET_STD, to_tensor
    from activevision.deploy import mirror
    from activevision.experiments import restoration_r1 as r1
    assert (mirror.SOURCE, mirror.G1_REINSPECT, mirror.EPS) == (g1.SOURCE, g1.REINSPECT, g3.EPS)
    assert (mirror.IMAGENET_MEAN, mirror.IMAGENET_STD, mirror.CLASSICAL) == (IMAGENET_MEAN, IMAGENET_STD, r1.CLASSICAL)
    path = research.sources["Iron_Stator"][1]["path"]
    capture, digest = mirror.source_image(path), mirror.sha256_file(path)
    assert np.array_equal(capture, g1.source_image(path)) and digest == artifacts.sha256_file(path)
    ours, theirs = mirror.Restorers(), g1.Restorers()
    for axis in ("lowlight", "blur"):
        for severity in (3, 4, 5):
            assert mirror.degradation_seed(digest, axis, severity) == g1.degradation_seed(digest, axis, severity)
            state = mirror.degraded(capture, digest, axis, severity)
            assert np.array_equal(state, g1.degraded(capture, digest, axis, severity))
            for size in g3.SIZES:
                view = mirror.view(state, size)
                assert np.array_equal(view, g1.view(state, size))
                assert np.array_equal(mirror.normalised(view), to_tensor(view).numpy())
                for restoration in ("none", *mirror.CLASSICAL):
                    assert np.array_equal(ours.restore(view, restoration), theirs.restore(view, restoration))
    p = np.array([0., 1e-9, .2, .5, .93, 1.])
    assert np.array_equal(mirror.logit(p), g3.logit(p)) and torch.is_tensor(to_tensor(capture))


@pytest.fixture(scope="module")
def onnx_bundles(research, tmp_path_factory):
    """The confirmed-shape bundle, with samples, and its ONNX conversion."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from activevision.deploy.onnx_export import export_onnx
    root = tmp_path_factory.mktemp("onnx")
    samples = {c: {f"{'anomalous' if s['label'] else 'normal'}_{s['source_sha256'][:8]}.png": s["path"]
                   for s in research.sources[c][:1]} for c in CATEGORIES}
    source = _bundle(research, root / "torch", TABLES["confirmed shape"], samples=samples)
    return source, export_onnx(source.root, root / "onnx")


def test_the_onnx_bundle_carries_the_same_policy_and_reaches_the_research_outcomes(research, onnx_bundles):
    from activevision.deploy.onnx_export import export_onnx
    source, onnx = onnx_bundles
    m = onnx.manifest
    assert m["runtime"] == "onnx" and m["derived_from"]["bundle_sha256"] == source.sha256
    assert {k: v for k, v in m.items() if k in source.manifest and k not in ("files", "created_at")} == \
           {k: v for k, v in source.manifest.items() if k not in ("files", "created_at")}
    assert set(m["files"]) == {"restorer.onnx", "recogniser.npz", *(f"looks/{c}_{s}.onnx" for c in CATEGORIES
                                                                   for s in g3.SIZES),
                               *(f for f in source.manifest["files"] if f.startswith("samples/"))}
    assert m["conversion_check"]["max_probability_gap"] < 1e-4 and m["conversion_check"]["max_restored_pixel_gap"] <= 1
    assert m["look_calibration"]["Iron_Stator_128"] == {"temperature": 1.3, "threshold": .5}
    with pytest.raises(FileExistsError):
        export_onnx(source.root, onnx.root)
    with pytest.raises(ValueError, match="must be a PyTorch bundle"):
        export_onnx(onnx.root, onnx.root.parent / "again")

    w = g5.prepare(research.ledger, research.maps, research.shifts)
    table = TABLES["confirmed shape"]
    applied = g5.TablePolicy(research.model, {k: tuple(v) for k, v in table.items()}, PRICES["gate"]) \
        .apply(w, PRICES).set_index("state_id")
    inspector = runtime.Inspector(onnx, device="cpu")
    assert inspector.device == "onnx-cpu"
    inspector.warm_up()
    for c in CATEGORIES:
        for s in research.sources[c]:
            capture, digest = runtime.read_capture(s["path"])
            for axis, severity in g4.conditions(digest):
                d = inspector.inspect(runtime.simulate(capture, digest, axis, severity) if severity else capture, c)
                r = applied.loc[g1.state_id(digest, axis, severity)]
                assert (d.restoration, d.second_look) == (r.restoration, bool(r.reinspect))
                assert d.confidence == pytest.approx(r.final_conf, abs=1e-4)
                assert (d.label == "anomalous") == (bool(r.final_correct) == bool(r.label))
                assert d.automated == (1 - r.final_conf <= REVIEW["threshold"])


def test_an_onnx_bundle_loads_and_inspects_without_torch_pandas_or_sklearn(research, onnx_bundles, tmp_path):
    import subprocess
    import sys
    _, onnx = onnx_bundles
    script = tmp_path / "no_torch.py"
    script.write_text(
        "import json, sys\n"
        "for name in ('torch', 'torchvision', 'timm', 'pandas', 'sklearn', 'scipy'):\n"
        "    sys.modules[name] = None  # any import of these now fails\n"
        "from activevision.deploy import bundle, cli, inspector, reviews\n"
        "loaded = bundle.load(sys.argv[1])\n"
        "decision, digest = cli.inspect_one(inspector.Inspector(loaded), sys.argv[2], 'Iron_Stator', ('lowlight', 4))\n"
        "print(json.dumps({'verdict': decision.verdict, 'restoration': decision.restoration}))\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "-I", str(script), str(onnx.root), research.sources["Iron_Stator"][0]["path"]],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["verdict"] in ("NORMAL", "ANOMALOUS", "REVIEW")


def test_a_critical_part_sends_every_normal_to_a_person_and_nothing_else_changes(research, tmp_path):
    inspector = runtime.Inspector(_bundle(research, tmp_path / "bundle", TABLES["confirmed shape"]), device="cpu")
    seen = set()
    for c in CATEGORIES:
        for s in research.sources[c]:
            capture, digest = runtime.read_capture(s["path"])
            for axis, severity in g4.conditions(digest):
                state = g1.degraded(capture, digest, axis, severity)
                usual, critical = inspector.inspect(state, c), inspector.inspect(state, c, critical=True)
                assert critical.critical and not usual.critical and critical.label == usual.label
                assert critical.confidence == usual.confidence and critical.cost_units == usual.cost_units
                if usual.verdict == "NORMAL":
                    assert critical.verdict == "REVIEW" and critical.steps[-1].startswith("Critical part")
                else:
                    assert critical.verdict == usual.verdict and critical.steps == usual.steps
                seen.add(usual.verdict)
    assert "NORMAL" in seen  # the rule was exercised


def test_a_persons_labels_are_logged_beside_the_decision_summarised_and_exported(research, tmp_path, capsys):
    from activevision.deploy import reviews
    samples = {"Iron_Stator": {"normal_x.png": research.sources["Iron_Stator"][0]["path"]}}
    bundle = _bundle(research, tmp_path / "bundle", TABLES["confirmed shape"], samples=samples)
    log = tmp_path / "reviews.jsonl"
    base = ["--bundle", str(bundle.root), "--device", "cpu", "--log", str(log)]
    sources = research.sources["Iron_Stator"]
    for path, label, extra in ((sources[0]["path"], "normal", []), (sources[1]["path"], "anomalous", ["--critical"]),
                               (sources[1]["path"], "normal", ["--simulate", "blur:4"])):
        assert cli.main(["review", path, "--category", "Iron_Stator", "--label", label, "--reviewer", "qa1", *extra,
                         *base]) == 0
    entries = reviews.load(log)
    assert [e["person_label"] for e in entries] == ["normal", "anomalous", "normal"]
    assert [e["bundle_sample"] for e in entries] == [True, False, False]
    assert entries[1]["critical"] and entries[2]["simulated"] == "blur:4" and {e["reviewer"] for e in entries} == {"qa1"}
    for e in entries:
        assert e["reason"] == ("audit" if e["policy_verdict"] != "REVIEW" else "review")
        assert e["agrees"] == (e["policy_label"] == e["person_label"])
    capsys.readouterr()
    assert cli.main(["reviews", "--bundle", str(bundle.root), "--log", str(log), "--export", str(tmp_path / "l.csv")]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["entries"], summary["on_bundle_samples"], summary["parts"]) == (3, 1, 1)
    assert summary["parts_with_conflicting_labels"] == 1  # the same part, labelled both ways
    exported = pd.read_csv(tmp_path / "l.csv")
    assert len(exported) == 2 and set(exported.conflicting) == {False, True}
    assert exported.set_index("image_sha256").loc[sources[1]["source_sha256"], "person_label"] == "normal"  # the latest
    capture, digest = runtime.read_capture(sources[0]["path"])
    decision = runtime.Inspector(bundle, device="cpu").inspect(capture, "Iron_Stator")
    with pytest.raises(ValueError, match="one of"):
        reviews.entry(bundle, decision, sources[0]["path"], digest, "defective")
    with open(log, "a", encoding="utf-8") as handle:
        handle.write("{broken\n")
    with pytest.raises(ValueError, match="line 4"):
        reviews.load(log)


def test_the_recorded_parity_check_covers_the_whole_holdout_under_the_committed_seal():
    record = json.loads((g1.ROOT / "artifacts/deploy_parity_cad3_g5.json").read_text())
    seal = (g1.ROOT / "artifacts/cad3_g5_confirmation_seal.json").read_bytes().replace(b"\r\n", b"\n")
    assert record["seal_sha256"] == hashlib.sha256(seal).hexdigest()
    assert (record["states"], record["sources"]) == (3150, 1050)
    assert record["agreement"]["decision"] == record["agreement"]["restoration"] == 1.
    assert record["identical_states"] >= record["states"] - 3
    assert record["states_the_scope_guard_sent_to_review"] == 0  # the guard is inert on the confirmed population


def test_the_onnx_parity_check_covers_the_whole_holdout_and_keeps_the_confirmed_figures():
    torch_record = json.loads((g1.ROOT / "artifacts/deploy_parity_cad3_g5.json").read_text())
    record = json.loads((g1.ROOT / "artifacts/deploy_parity_cad3_g5_onnx.json").read_text())
    assert record["seal_sha256"] == torch_record["seal_sha256"] and record["bundle_sha256"] != torch_record["bundle_sha256"]
    assert record["device"].startswith("onnx-") and (record["states"], record["sources"]) == (3150, 1050)
    assert record["agreement"]["restoration"] == 1. and record["identical_states"] >= record["states"] - 5
    assert record["states_the_scope_guard_sent_to_review"] == 0
    assert record["inspector"]["accuracy"] == pytest.approx(record["recorded"]["accuracy"], abs=1e-3)
    assert record["inspector"]["automated_error_rate"] <= .10  # still under the gate's ceiling
