import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("shape", [(256, 256, 3), (224, 224, 3), (96, 96, 3), (300, 180, 3), (180, 300, 3)])
def test_tensor_is_identical_to_training_transform(shape: tuple[int, int, int]) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from app.services.resnet import prepare_tensor

    root = Path(__file__).resolve().parents[2]
    namespace = {"np": np, "cv2": cv2, "torch": torch}
    for filename, names in [
        ("of_baseline.py", {"MEAN", "STD", "resize", "to_tensor"}),
        ("resnet_finetune.py", {"augment"}),
    ]:
        tree = ast.parse((root / "src/notebook_src" / filename).read_text())
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                nodes.append(node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in names for target in node.targets
            ):
                nodes.append(node)
        module = ast.Module(body=nodes, type_ignores=[])
        exec(compile(module, filename, "exec"), namespace)
    image = np.random.default_rng(42).integers(0, 256, shape, dtype=np.uint8)
    expected = namespace["to_tensor"]([namespace["augment"](image, "none", np.random.default_rng(42))])
    actual = prepare_tensor(image)
    assert actual.shape == (1, 3, 224, 224)
    assert actual.dtype == torch.float32 and actual.device.type == "cpu"
    assert torch.equal(actual, expected)


def test_face_policy_and_explicit_precropped_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from PIL import Image

    from app.schemas.api import FaceBox

    module = importlib.import_module("app.services.resnet")
    captured = {}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(512, 1)

        def forward(self, tensor):
            captured["tensor"] = tensor
            captured["inference_mode"] = torch.is_inference_mode_enabled()
            return torch.tensor([[0.0]])

    def build(*, weights):
        assert weights is None
        return Model()

    def load(path, *, map_location, weights_only):
        assert path == Path("weights.pt") and map_location == "cpu" and weights_only is True
        return {"fc.weight": torch.zeros((1, 512)), "fc.bias": torch.zeros(1)}

    class Cropper:
        result = None
        calls = 0

        def crop(self, image):
            self.calls += 1
            return self.result

    monkeypatch.setattr(module, "resnet18", build)
    monkeypatch.setattr(torch, "load", load)
    cropper = Cropper()
    predictor = module.ResNetPredictor(Path("weights.pt"), cropper)
    assert not predictor.model.training
    assert all(
        parameter.device.type == "cpu" and not parameter.requires_grad
        for parameter in predictor.model.parameters()
    )
    image = Image.new("RGB", (300, 240), (30, 80, 120))
    missing = predictor.predict(image)
    assert missing.probability is None and missing.face is None
    assert "tensor" not in captured
    manual = predictor.predict(image, precropped=True)
    assert manual.probability == 0.5 and manual.face is None and cropper.calls == 1
    assert torch.equal(captured["tensor"], module.prepare_tensor(np.asarray(image)))
    crop = np.full((256, 256, 3), 220, dtype=np.uint8)
    box = FaceBox(x=10, y=20, w=60, h=90)
    cropper.result = SimpleNamespace(image=crop, face=box)
    detected = predictor.predict(image)
    assert detected.probability == 0.5 and detected.face == box and cropper.calls == 2
    assert torch.equal(captured["tensor"], module.prepare_tensor(crop))
    assert captured["inference_mode"] is True
