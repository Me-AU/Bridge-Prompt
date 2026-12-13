"""Verify one experimental frame loader using three generated PNGs and one XML line."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import torch


def main():
    path = Path(__file__).resolve().parent / "datasets" / "new_datasets.py"
    # Load only this experiment, without the project's training package.
    spec = importlib.util.spec_from_file_location("frame_experiment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        frames = root / "clip"
        frames.mkdir()
        # Numeric order differs from alphabetical order for frame 10.
        for index, red in [(10, 240), (2, 120), (1, 60)]:
            Image.new("RGB", (8, 6), (red, 0, 0)).save(frames / f"img_{index}.png")
        (root / "sample.xml").write_text(
            '<annotations><image id="clip"><polyline points="1,2,3,4"/></image></annotations>',
            encoding="utf-8")
        fixture = module.GTEA_KPD(frame_dir=str(root), label_dir=str(root), num_frames=4)
        assert len(fixture) == 1
        indices = fixture.frame_sampler(("clip", 0, 1), 3).tolist()
        assert indices == [0, 1, 2, 2]
        clip, points = fixture[0]
        assert list(clip.shape) == [4, 3, 6, 8]
        torch.testing.assert_close(points, torch.tensor([[1., 2., 3., 4.]]))
        red_values = (clip[:, 0, 0, 0] * 255).round().int().tolist()
        assert red_values == [60, 120, 240, 240]
        print("Frame indices", indices)
        print("Red values", red_values)
        print("PASS numeric sorting, repeat-last sampling and one XML annotation")


if __name__ == "__main__":
    main()
