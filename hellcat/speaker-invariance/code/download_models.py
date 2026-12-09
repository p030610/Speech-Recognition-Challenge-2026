"""Download the public WeSpeaker ONNX checkpoints at pinned revisions and record their SHA256."""
import json
import sys
import urllib.request

from common import MODEL_DIR, MODELS, sha256


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(MODELS)
    manifest_path = MODEL_DIR/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in names:
        repo, revision, filename, licence = MODELS[name]
        url = f'https://huggingface.co/{repo}/resolve/{revision}/{filename.replace("+", "%2B")}'
        target = MODEL_DIR/f'{name}.onnx'
        if not target.exists():
            part = target.with_suffix('.part')
            urllib.request.urlretrieve(url, part)
            part.rename(target)
        manifest[name] = {'repository': repo, 'revision': revision, 'file': filename, 'url': url, 'license': licence,
                          'bytes': target.stat().st_size, 'sha256': sha256(target)}
        print(name, manifest[name]['bytes'], manifest[name]['sha256'], flush=True)
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
