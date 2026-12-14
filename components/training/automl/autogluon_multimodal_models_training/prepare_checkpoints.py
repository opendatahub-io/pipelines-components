"""Prepare the pinned TIMM checkpoints during the AutoMM image build."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a checkpoint file."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare_checkpoints(destination: Path) -> None:
    """Download verified Hub files and export each backbone for AutoMM's local loader."""
    import timm
    import torch

    checkpoints = json.loads(Path(__file__).with_name("checkpoints.json").read_text(encoding="utf-8"))
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for checkpoint, metadata in checkpoints.items():
        source = f"https://huggingface.co/timm/{checkpoint}"
        revision = metadata["revision"]
        with TemporaryDirectory(prefix="automm-checkpoint-") as source_directory:
            source_path = Path(source_directory)
            for filename, expected_digest in metadata["sha256"].items():
                url = f"{source}/resolve/{revision}/{filename}"
                file_path = source_path / filename
                with urlopen(url, timeout=120) as response, file_path.open("wb") as target:
                    copyfileobj(response, target)
                if sha256(file_path) != expected_digest:
                    raise ValueError(f"SHA-256 mismatch for {url}")

            config = json.loads((source_path / "config.json").read_text(encoding="utf-8"))
            # TIMM applies checkpoint filters and drops the upstream classification head.
            backbone = timm.create_model(
                checkpoint,
                pretrained=True,
                num_classes=0,
                pretrained_cfg_overlay={
                    "file": str(source_path / "model.safetensors"),
                    "source": "",
                    "hf_hub_id": None,
                    "url": None,
                },
            )

        model_directory = destination / checkpoint
        model_directory.mkdir(exist_ok=True)
        config_file = model_directory / "config.json"
        weights_file = model_directory / "pytorch_model.bin"
        config.update(num_classes=0, num_features=backbone.num_features)
        config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        torch.save(backbone.state_dict(), weights_file)
        manifest[checkpoint] = {
            "source": source,
            "revision": revision,
            "license": metadata["license"],
            "upstream_sha256": metadata["sha256"],
            "packaged_sha256": {path.name: sha256(path) for path in (config_file, weights_file)},
        }
        print(f"Prepared {checkpoint} at {revision}")

    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare_checkpoints(parser.parse_args().destination)
