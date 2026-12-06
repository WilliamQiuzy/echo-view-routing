"""Resolve a frozen subset across old and new video-ID schemes, without media I/O."""
import csv
from pathlib import Path


def resolve_subset(path, rows):
    by_id = {r['video_id']: r['video_id'] for r in rows}
    by_path = {str(Path(r['input_path']).resolve()): r['video_id'] for r in rows}
    by_relative = {r['relative_input_path']: r['video_id'] for r in rows}
    selected = []
    with Path(path).open(newline='') as stream:
        for record in csv.DictReader(stream):
            matches = set()
            if record.get('video_id') in by_id:
                matches.add(by_id[record['video_id']])
            for key in ('input_path', 'absolute_input_path'):
                if record.get(key):
                    value = by_path.get(str(Path(record[key]).resolve()))
                    if value is None: raise ValueError('Subset input path absent from manifest: '+record[key])
                    matches.add(value)
            for key in ('relative_input_path', 'relative_path'):
                if record.get(key):
                    value = by_relative.get(record[key])
                    if value is None: raise ValueError('Subset relative path absent from manifest: '+record[key])
                    matches.add(value)
            if len(matches) != 1:
                raise ValueError('Subset row has unresolved or conflicting identity: '+str(record))
            selected.append(matches.pop())
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Subset must be nonempty and contain unique videos')
    return selected
