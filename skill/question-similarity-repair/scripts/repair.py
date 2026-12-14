#!/usr/bin/env python3
"""In-memory, model-driven CSV repair. Only writes the final output."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath

HEADER = ['原题目', '语义相同', '同模板变式', '同知识点不同考查', '关联知识点', '同学科不同知识点']


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, separators=(',', ':')), flush=True)


def natural(s):
    return [int(x) if x.isdigit() else x.casefold() for x in re.split(r'(\d+)', s)]


def valid_name(name):
    p = PurePosixPath(name)
    return (not p.is_absolute() and bool(p.parts) and not any(x.startswith('.') or x == '__MACOSX' for x in p.parts)
            and '\\' not in name and p.suffix.lower() == '.csv')


def inputs(source):
    if source.is_dir():
        for p in sorted(source.rglob('*'), key=lambda x: natural(x.as_posix())):
            name = p.relative_to(source).as_posix()
            if p.is_file() and not p.is_symlink() and valid_name(name):
                yield name, p.read_bytes()
    elif source.is_file() and source.suffix.lower() == '.zip':
        with zipfile.ZipFile(source) as z:
            for entry in sorted(z.infolist(), key=lambda x: natural(x.filename)):
                if not entry.is_dir() and valid_name(entry.filename):
                    yield entry.filename, z.read(entry)
    elif source.is_file() and source.suffix.lower() == '.csv':
        yield source.name, source.read_bytes()
    else:
        raise ValueError('输入必须为 CSV、目录或 ZIP')


def load(source):
    files = {}
    for name, data in inputs(source):
        if name in files:
            raise ValueError(f'重复文件名：{name}')
        reader = csv.reader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
        if next(reader, None) != HEADER:
            raise ValueError(f'{name}: 表头与六列规范不符')
        rows = []
        for line, row in enumerate(reader, 1):
            if len(row) != 6:
                raise ValueError(f'{name}: 第 {line} 行字段数不是 6')
            rows.append(row)
        files[name] = rows
    if not files:
        raise ValueError('没有找到 CSV 文件')
    return files


def validate(batch, decision):
    if not isinstance(decision, dict) or set(decision) != {'batch', 'rows'} or decision['batch'] != batch['batch']:
        raise ValueError('批次标识或提交结构不正确')
    entries = decision['rows']
    expected = {r['id']: r['q'] for r in batch['rows']}
    if not isinstance(entries, list) or any(not isinstance(e, dict) or type(e.get('id')) is not int for e in entries):
        raise ValueError('rows 必须包含有效整数 id')
    if sorted(e['id'] for e in entries) != sorted(expected):
        raise ValueError('必须提交全部行且不得重复')
    result = {}
    for e in entries:
        i = e['id']
        if set(e) == {'id', 'delete'} and e['delete'] is True:
            result[i] = None
            continue
        if set(e) != {'id', 'changes'} or not isinstance(e['changes'], dict):
            raise ValueError(f'id={i}: 只允许 changes 或 delete:true')
        fixed = expected[i].copy()
        for k, v in e['changes'].items():
            if k not in ('1', '2', '3', '4', '5') or not isinstance(v, str) or not v.strip():
                raise ValueError(f'id={i}: 修改字段或内容无效')
            fixed[int(k)] = v
        if any(not x.strip() for x in fixed):
            raise ValueError(f'id={i}: 不得保留空字段')
        # Exact equality only; case, symbols and whitespace may change meaning.
        if any(fixed[0] == x for x in fixed[2:]):
            raise ValueError(f'id={i}: 负样本与原题完全相同')
        result[i] = fixed
    return [result[i] for i in expected if result[i] is not None]


def csv_bytes(rows):
    buf = io.StringIO(newline='')
    w = csv.writer(buf)
    w.writerow(HEADER)
    w.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')


def run(source, output, size, workers=1):
    if not 1 <= size <= 100:
        raise ValueError('size 必须为 1–100')
    if not 1 <= workers <= 32:
        raise ValueError('workers 必须为 1–32')
    single = source.is_file() and source.suffix.lower() == '.csv'
    if output.suffix.lower() != ('.csv' if single else '.zip'):
        raise ValueError('单 CSV 输出 .csv；目录或 ZIP 输出 .zip')
    if output.exists() or output.is_symlink():
        raise ValueError('输出文件已存在，不覆盖')
    if not output.parent.is_dir():
        raise ValueError('输出的父目录必须已存在')
    if source.is_dir() and output.resolve().is_relative_to(source.resolve()):
        raise ValueError('输出不能放在输入目录内')
    files = load(source)
    # Preserve source order independently of the order of completed batches.
    completed = {name: {} for name in files}

    def batches():
        for name, rows in files.items():
            for start in range(0, len(rows), size):
                batch = {'batch': hashlib.sha256(f'{name}\0{start}'.encode()).hexdigest()[:24],
                         'file': name, 'rows': [{'id': i+1, 'line': i+1, 'q': rows[i]}
                         for i in range(start, min(start+size, len(rows)))]}
                yield start, batch

    pending = iter(batches())
    while True:
        window = list(itertools.islice(pending, workers))
        if not window:
            break
        outstanding = {batch['batch']: (start, batch) for start, batch in window}
        emit({'batches': [batch for _, batch in window]} if workers > 1 else window[0][1])
        while outstanding:
            line = sys.stdin.readline()
            if not line:
                raise ValueError('输入中断，未生成任何输出文件')
            key = None
            try:
                decision = json.loads(line)
                if not isinstance(decision, dict) or not isinstance(decision.get('batch'), str):
                    raise ValueError('缺少有效批次标识')
                key = decision['batch']
                if key not in outstanding:
                    raise ValueError('批次不属于当前待提交窗口或已接收')
                start, batch = outstanding[key]
                accepted = validate(batch, decision)
            except (ValueError, TypeError) as e:
                emit({'error': str(e), 'batch': key})
                continue
            completed[batch['file']][start] = accepted
            del outstanding[key]
            if workers > 1:
                emit({'accepted': key})
    fixed = {name: [row for start in sorted(parts) for row in parts[start]]
             for name, parts in completed.items()}
    # Assemble the final artifact entirely in RAM before creating the output.
    if single:
        payload = csv_bytes(next(iter(fixed.values())))
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for name, rows in fixed.items():
                z.writestr(name, csv_bytes(rows))
        payload = buf.getvalue()
    created = False
    try:
        with output.open('xb') as f:
            created = True
            f.write(payload)
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise
    emit({'done': str(output)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--size', type=int, default=30)
    p.add_argument('--workers', type=int, default=1, help='并行待审核批次数；子 Agent 由宿主调度')
    a = p.parse_args()
    try:
        run(a.source, a.output, a.size, a.workers)
    except (ValueError, OSError, csv.Error, zipfile.BadZipFile) as e:
        emit({'error': str(e), 'fatal': True})
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
