#!/usr/bin/env python3
"""Deterministic CSV pipeline; generation is performed by the invoking Agent."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

FIELDS = ['原题目','语义相同','同模板变式','同知识点不同考查','关联知识点','同学科不同知识点']
HEADERS = {'原题目','题目','原始题目','题干','原题干','原始题干','问题','question','questions','question_text','stem','text','original_question','title','题目内容','试题题干'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def dump(path, value):
    atomic(path, (json.dumps(value, ensure_ascii=False, separators=(',',':'))+'\n').encode('utf-8'))


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def show(value):
    print(json.dumps(value, ensure_ascii=False, separators=(',',':')))


def read_input(raw, encoding, header):
    encodings = ['utf-8-sig','gb18030'] if encoding == 'auto' else [encoding]
    for enc in encodings:
        try:
            content = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('无法识别编码，请使用 --encoding 指定。')
    records = list(csv.reader(io.StringIO(content, newline=''), strict=True))
    # An empty physical line is treated as an empty original record, not discarded.
    records = [r if r else [''] for r in records]
    for i,r in enumerate(records,1):
        require(len(r)==1, f'输入第 {i} 个逻辑记录不是单列 CSV（实际 {len(r)} 列），请先正确引用含逗号的题干。')
    has_header = header=='yes' or (header=='auto' and bool(records) and records[0][0].strip().casefold() in HEADERS)
    if has_header:
        require(bool(records), '输入没有标题行。')
        records = records[1:]
    return [r[0] for r in records], enc, has_header


def normalized(s):
    # Conservative surface-only comparison: remove spacing and common sentence punctuation.
    # Preserve math symbols, hyphens, slashes, decimal separators and other content.
    s=unicodedata.normalize('NFC',s)
    return re.sub(r'[\s，。！？；：、？！“”‘’（）「」『』()!?;:\"]+', '',s)


def init(a):
    src = Path(a.input).expanduser().resolve()
    out = Path(a.output).expanduser().resolve() if a.output else src.with_name(src.stem+'_similarity.csv')
    require(src != out, '不得覆盖输入文件')
    require(1 <= a.batch_size <= 100, '批大小须为1–100')
    w = Path(str(out)+'.work')
    raw = src.read_bytes()
    questions, enc, header = read_input(raw, a.encoding, a.header)
    require(bool(questions), '没有题干数据')
    m = {'version':2,'input':str(src),'output':str(out),'sha256':hashlib.sha256(raw).hexdigest(),
         'batch_size':a.batch_size,'encoding':enc,'has_header':header,'skip_invalid':a.skip_invalid,'questions':questions}
    out.parent.mkdir(parents=True, exist_ok=True)
    w.mkdir(exist_ok=True)
    manifest = w/'manifest.json'
    if manifest.exists():
        require(load(manifest)==m, '工作目录版本、输入或配置不一致；请恢复配置或指定新输出路径')
    else:
        require(not out.exists(), '输出已存在，请指定新路径')
        require(not any(w.iterdir()), '工作目录非空且无manifest')
        dump(manifest,m)
    return w,m


def batch(w,m,i):
    start=i*m['batch_size']
    return [[j+1,m['questions'][j]] for j in range(start,min(start+m['batch_size'],len(m['questions'])))]


def resultpath(w,i):
    return w/f'batch-{i+1:06d}.json'


def total_batches(m):
    return (len(m['questions'])+m['batch_size']-1)//m['batch_size']


def next_index(w,m):
    return next((i for i in range(total_batches(m)) if not resultpath(w,i).exists()),total_batches(m))


def validate(q, rows):
    require(isinstance(rows,list),'响应必须为JSON数组')
    expected=dict(q); found={}
    for r in rows:
        require(isinstance(r,list) and bool(r),'记录必须为非空数组')
        i=r[0]
        require(type(i) is int and i in expected,f'未知ID：{i}')
        require(i not in found,f'重复ID：{i}')
        if len(r)==3 and r[1]=='!':
            require(isinstance(r[2],str) and r[2].strip(),f'ID {i}: 缺少异常原因')
        else:
            require(len(r)==6,f'ID {i}: 需要5道新题')
            require(expected[i].strip(),f'ID {i}: 空原题须标异常')
            seen={normalized(expected[i])}
            for j,s in enumerate(r[1:],1):
                require(isinstance(s,str) and s.strip() and normalized(s),f'ID {i}: 第{j}类为空')
                v=normalized(s)
                require(v not in seen,f'ID {i}: 第{j}类文字重复或仅表面差异')
                seen.add(v)
        found[i]=r
    require(set(found)==set(expected),f'缺少ID：{sorted(set(expected)-set(found))}')
    return [found[i] for i,_ in q]


def finish(w,m):
    out=Path(m['output']); src=Path(m['input']); report=w/'report.json'
    require(out.resolve()!=src.resolve() and report.resolve()!=src.resolve(),'输出路径与输入冲突')
    buf=io.StringIO(newline=''); buf.write(','.join(FIELDS)+'\r\n')
    writer=csv.writer(buf,quoting=csv.QUOTE_ALL,lineterminator='\r\n')
    invalid=[]; ok=0; expected=[]
    for i in range(total_batches(m)):
        for r in validate(batch(w,m,i),load(resultpath(w,i))):
            original=m['questions'][r[0]-1]
            if len(r)==3:
                invalid.append({'id':r[0],'original_question':original,'reason':r[2]})
                if m['skip_invalid']: continue
                writer.writerow([original]+['']*5)
            else:
                writer.writerow([original]+r[1:]); ok+=1
            expected.append(original)
    check=list(csv.reader(io.StringIO(buf.getvalue(),newline=''),strict=True))
    require(check[0]==FIELDS and all(len(r)==6 for r in check[1:]) and [r[0] for r in check[1:]]==expected,'CSV自检失败')
    data=buf.getvalue().encode('utf-8-sig')
    summary={'output':str(out),'ok':ok,'invalid':len(invalid)}
    stats={**summary,'input_records':len(m['questions']),'output_records':len(expected),'skip_invalid':m['skip_invalid'],
           'usable_pairs':ok*5,'positive_pairs':ok,'negative_pairs':ok*4,'invalid_details':invalid,
           'semantic_validation':'Agent self-review; script checks structure and surface duplicates only.'}
    require(not out.exists() or out.read_bytes()==data,'已有不同内容的输出，请指定新路径')
    if not out.exists(): atomic(out,data)
    dump(report,stats)
    if invalid: summary['report']=str(report)
    show(summary)


def run(a):
    if a.input:
        require(a.response is None,'首次运行不可提交响应')
        w,m=init(a)
    else:
        w=Path(a.work).expanduser().resolve()
        m=load(w/'manifest.json')
        require(m.get('version')==2,'旧工作目录不兼容，请使用原版本继续')
        require(a.output is None and a.header=='auto' and a.encoding=='auto' and a.batch_size==40 and not a.skip_invalid,'续跑使用初始化配置，不可重设参数')
    i=next_index(w,m)
    if a.response is not None:
        require(i<total_batches(m),'所有批次已提交；请直接续跑导出')
        rows=json.load(sys.stdin) if a.response=='-' else load(a.response)
        rows=validate(batch(w,m,i),rows)
        dump(resultpath(w,i),rows)
        i=next_index(w,m)
    if i==total_batches(m):
        finish(w,m)
    else:
        result={'q':batch(w,m,i)}
        if a.input: result={'work':str(w),**result}
        show(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('run')
    g=s.add_mutually_exclusive_group(required=True)
    g.add_argument('--input'); g.add_argument('--work')
    s.add_argument('--output'); s.add_argument('--header',choices=['auto','yes','no'],default='auto')
    s.add_argument('--encoding',default='auto'); s.add_argument('--batch-size',type=int,default=40)
    s.add_argument('--skip-invalid',action='store_true'); s.add_argument('--response')
    a=p.parse_args()
    try: run(a)
    except (ValueError,OSError,csv.Error,LookupError) as e:
        print(f'ERROR: {e}',file=sys.stderr); return 1
    return 0

if __name__=='__main__':
    sys.exit(main())
