from pathlib import Path
import modal

app = modal.App("xiaohua-corpus")
vol = modal.Volume.from_name("xiaohua-zh25-v1", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy==2.2.6", "requests==2.32.4", "tokenizers==0.22.2"
).env({"RAYON_NUM_THREADS": "8"}).add_local_python_source("prepare", "curate")


@app.function(image=image, cpu=8, memory=8192, timeout=3600, volumes={"/store": vol})
def build():
    from prepare import prepare
    from curate import curate
    path = Path("/store/corpus")
    if not (path / "manifest.json").exists():
        prepare(Path("/tmp/raw"), path)
        vol.commit()
    if not (path / "curation.json").exists():
        curate(path)
        vol.commit()
    print((path / "manifest.json").read_text())


@app.local_entrypoint()
def main():
    build.remote()
