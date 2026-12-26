"""Specialist classifiers: head arithmetic, fusion with the VLM, wiring, and split hygiene (no model weights needed)."""

import json

import numpy as np
import pytest

from medrag.agent import MedRAGAgent
from medrag.agent.graph import build_vision_model
from medrag.config import ROOT_DIR, Settings
from medrag.datasets import label_report
from medrag.imaging import synthetic
from medrag.imaging.analysis import Finding
from medrag.imaging.specialist import (
    FINDING_TEXT,
    HEADS_DIR,
    SpecialistClassifier,
    SpecialistVLM,
    optic_disc_box,
)

PNG = synthetic.to_png_bytes(synthetic.chest_xray("effusion", seed=1))


class FixedFeatures:
    def __init__(self, x):
        self.x = np.asarray(x, dtype=np.float32)

    def features(self, image_png):
        return self.x


def classifier(tmp_path, x):
    """Two heads that simply read one feature each: positive above 0."""
    head = {"mean": [0, 0], "scale": [1, 1], "concepts": {
        "pleural effusion": {"coef": [1, 0], "intercept": 0, "threshold": 0.5},
        "cardiomegaly": {"coef": [0, 1], "intercept": 0, "threshold": 0.5}}}
    (tmp_path / "xray.json").write_text(json.dumps(head))
    return SpecialistClassifier({"xray": FixedFeatures(x)}, tmp_path)


class FakeVLM:
    name = "vlm"

    def __init__(self, *findings):
        self.findings = list(findings)

    def describe(self, image_png, modality, question=""):
        return self.findings


def test_heads_and_thresholds(tmp_path):
    c = classifier(tmp_path, [2, -2])
    p = c.predict(PNG, "xray")
    assert p["pleural effusion"] == pytest.approx(1 / (1 + np.exp(-2))) and p["cardiomegaly"] < 0.5
    assert [f.concept for f in c.describe(PNG, "xray")] == ["pleural effusion"]
    assert [f.concept for f in classifier(tmp_path, [-1, -1]).describe(PNG, "xray")] == ["normal chest radiograph"]


def test_fusion_keeps_agreed_wording_and_overrules_the_vlm(tmp_path):
    vlm = FakeVLM(Finding("Moderate left pleural effusion.", "pleural effusion", "left base", 0.9),
                  Finding("The heart is enlarged.", "cardiomegaly", "", 0.9),
                  Finding("Healed rib fracture.", "rib fracture", "right", 0.9))
    m = SpecialistVLM(classifier(tmp_path, [2, -2]), vlm)
    out = m.describe(PNG, "xray")
    assert [f.concept for f in out] == ["pleural effusion", "rib fracture"]
    assert out[0].text == "Moderate left pleural effusion."
    assert "not confirmed by a specialist classifier" in out[1].text and out[1].confidence <= 0.3
    assert len(m.last_disagreements) == 1 and "cardiomegaly" in m.last_disagreements[0]


def test_classifier_finding_is_reported_even_if_the_vlm_missed_it(tmp_path):
    m = SpecialistVLM(classifier(tmp_path, [2, -2]), FakeVLM(Finding("Normal.", "normal chest radiograph")))
    assert [f.concept for f in m.describe(PNG, "xray")] == ["pleural effusion"]


def test_overruled_findings_reach_the_trace_and_vlm_failure_blocks_verified(tmp_path, pipeline):
    s = Settings(mode="offline", kb_dirs=[ROOT_DIR / "data" / "knowledge_base"])
    vlm = SpecialistVLM(classifier(tmp_path, [2, -2]), FakeVLM(Finding("Enlarged heart.", "cardiomegaly")))
    st = MedRAGAgent(pipeline, s, vlm=vlm).run("review", modality="xray", image_png=PNG)
    inspect = next(t for t in st.trace if t["node"] == "inspect_image")
    assert inspect["overruled"] == ["cardiomegaly (classifier negative)"]

    class Broken:
        name = "broken"

        def describe(self, *a):
            raise TimeoutError("down")

    st = MedRAGAgent(pipeline, s, vlm=SpecialistVLM(classifier(tmp_path, [2, -2]), Broken())).run(
        "review", modality="xray", image_png=PNG)
    assert [f.concept for f in st.findings] == ["pleural effusion"]  # the classifier result survives
    assert st.status == "needs_review" and st.errors


def test_vision_setting():
    class Enc:
        pass

    assert build_vision_model(Settings(mode="offline")).name == "offline-heuristic-vlm"
    assert build_vision_model(Settings(mode="real", vision="vlm")).name == "qwen2.5-vl"
    assert build_vision_model(Settings(mode="real", vision="specialist"), Enc()).vlm is None
    assert build_vision_model(Settings(mode="real", vision="fused"), Enc()).name == "qwen2.5-vl+specialist"
    with pytest.raises(ValueError):
        build_vision_model(Settings(mode="real", vision="typo"), Enc())


def test_finding_texts_are_read_back_by_the_evaluation_labeller():
    for concept, text in FINDING_TEXT.items():
        labels = label_report(text)
        assert [c for c, v in labels.items() if v] == ([concept] if concept in labels else [])


def test_normal_result_says_what_was_assessed_and_reads_as_normal(tmp_path):
    f = classifier(tmp_path, [-1, -1]).describe(PNG, "xray")[0]
    assert "cardiomegaly or pleural effusion" in f.text and "only these findings were assessed" in f.text
    assert not any(label_report(f.text).values())


@pytest.mark.parametrize("modality", ["xray", "fundus", "histopathology"])
def test_shipped_heads_are_complete(modality):
    h = json.loads((HEADS_DIR / f"{modality}.json").read_text())
    assert h["concepts"] and set(h["concepts"]) <= set(FINDING_TEXT)
    for c in h["concepts"].values():
        assert len(c["coef"]) == len(h["mean"]) == len(h["scale"]) and 0 < c["threshold"] < 1
    # a head that cannot discriminate must not be shipped
    # ... nor one that fails on another hospital's images
    good = {c for c, m in h["metrics"].items() if m["cv_auroc"] >= 0.70 and m.get("validation_auroc", 1) >= 0.70}
    assert good == set(h["concepts"]) == {c for c, m in h["metrics"].items() if m["shipped"]}


def test_optic_disc_is_inside_the_crop():
    img = synthetic.fundus("normal", seed=1)
    a = np.asarray(img.convert("RGB"), dtype=int)
    ys, xs = np.nonzero((a[..., 0] > 235) & (a[..., 1] > 215) & (a[..., 2] > 170))
    x0, y0, x1, y1 = optic_disc_box(img)
    assert x0 < xs.mean() < x1 and y0 < ys.mean() < y1


def test_breakhis_split_is_by_patient_and_class():
    from medrag.imaging.train_heads import breakhis_test_patients

    patients = {(f"b{i}", 0) for i in range(20)} | {(f"m{i}", 1) for i in range(40)}
    test = breakhis_test_patients(patients)
    assert sum(p[0] == "b" for p in test) == 7 and sum(p[0] == "m" for p in test) == 14
    assert test == breakhis_test_patients(patients)


def test_report_summary_names_findings_that_were_not_assessed(pipeline):
    s = Settings(mode="offline", kb_dirs=[ROOT_DIR / "data" / "knowledge_base"])
    n = len(json.loads((HEADS_DIR / "xray.json").read_text())["mean"])
    vlm = SpecialistVLM(SpecialistClassifier({"xray": FixedFeatures(np.zeros(n))}))
    st = MedRAGAgent(pipeline, s, vlm=vlm).run("review", modality="xray", image_png=PNG)
    assert "Not reliably assessed on this image: nodule, pneumothorax, tuberculosis." in st.draft.summary
    text_only = MedRAGAgent(pipeline, s, vlm=vlm).run("review", modality="xray")
    assert "Not reliably assessed" not in text_only.draft.summary


def test_carcinoma_heads_only_apply_to_their_own_tissue():
    h = json.loads((HEADS_DIR / "histopathology.json").read_text())
    mean, scale, w = np.array(h["mean"]), np.array(h["scale"]), np.array(h["router"]["coef"])
    for sign, expected in ((-1, "carcinoma"), (1, "colorectal carcinoma")):
        clf = SpecialistClassifier({"histopathology": FixedFeatures(mean + scale * w * sign * 1e3)})
        assert list(clf.predict(PNG, "histopathology")) == [expected]


def test_open_dataset_labels():
    from medrag.imaging.open_datasets import nih_labels

    y = nih_labels("Mass|Pneumothorax")
    assert y["nodule"] == 1 and y["pneumothorax"] == 1 and y["pleural effusion"] == 0
    assert not any(nih_labels("No Finding").values())
