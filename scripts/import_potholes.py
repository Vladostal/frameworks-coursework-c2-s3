"""Extract only paired train files from the original Roboflow v1 ZIP."""
import argparse
from pathlib import Path
import tempfile
import zipfile

from prepare_pothole_folds import build_folds
from prepare_image_full import FULL_IMAGES, FULL_SPLITS, originals

SOURCE = 'https://universe.roboflow.com/project-ssayl/potholes-detection-d4rma/dataset/1'


def extract_train(archive, output, expected=11068):
    with zipfile.ZipFile(archive) as data:
        root = 'data/raw/potholes/' if 'data/raw/potholes/data.yaml' in data.NameToInfo else ''
        if 'potholes-detection-d4rma' not in data.read(root + 'data.yaml').decode():
            raise ValueError('Wrong Roboflow project')
        selected = {}
        for folder, ext in [('images', '.jpg'), ('labels', '.txt')]:
            prefix = root + f'train/{folder}/'
            files = [n for n in data.namelist() if n.startswith(prefix) and n.endswith(ext)]
            if len(files) != expected or len({Path(n).stem.casefold() for n in files}) != expected:
                raise ValueError(f'Unexpected number of unique train {folder}: {len(files)}')
            if any(Path(n).parent.as_posix() != prefix[:-1] or data.getinfo(n).file_size > 16000000 for n in files):
                raise ValueError('Unexpected train file')
            selected[folder] = {Path(n).stem:n for n in files}
        if selected['images'].keys() != selected['labels'].keys():
            raise ValueError('Unpaired train files')
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            for folder, items in selected.items():
                target = Path(temp)/'train'/folder
                target.mkdir(parents=True)
                for name in items.values():
                    (target/Path(name).name).write_bytes(data.read(name))
            Path(temp).rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    if FULL_SPLITS.exists():
        parser.error('Existing split will not be overwritten')
    extract_train(args.archive, FULL_IMAGES)
    print(build_folds(FULL_IMAGES, FULL_SPLITS, SOURCE, 42))
    train, val = originals()
    print(len(train), 'training images,', len(val), 'validation images')
