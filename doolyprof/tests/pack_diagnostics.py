"""Pack diagnostic evidence without following checkpoint links or copying weights."""
import argparse
import json
from pathlib import Path
import zipfile

WEIGHTS={'.safetensors','.bin','.pt','.pth','.onnx','.gguf'}


def pack(root,destination):
    root,destination=Path(root).resolve(),Path(destination).resolve()
    if root==destination or root in destination.parents:
        raise ValueError('Archive must be outside the evidence directory')
    references=[]
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            relative=str(path.relative_to(root))
            if path.is_symlink():
                references.append(dict(path=relative,target=str(path.resolve()),kind='symlink'))
            elif path.is_file() and path.suffix in WEIGHTS:
                references.append(dict(path=relative,kind='weight-payload-omitted'))
            elif path.is_file():archive.write(path,relative)
        archive.writestr('excluded-weight-references.json',json.dumps(references,indent=2))
    return destination


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    print(pack(a.root,a.out or a.root.with_suffix('.zip')))
