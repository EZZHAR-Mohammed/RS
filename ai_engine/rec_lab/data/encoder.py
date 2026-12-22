"""Sentence Transformers frozen MiniLM, CPU dynamic quantization."""
import json
import subprocess

from .acquire import RAW, digest

MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REV = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
CACHE = RAW.parent/'embeddings'
SIGNED = {'tokenizer.json':'2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8',
'onnx/model_quint8_avx2.onnx':'98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f'}


def fetch() -> None:
    CACHE.mkdir(exist_ok=True, parents=True)
    for name, expected in SIGNED.items():
        path = CACHE/name.split('/')[-1]
        if not path.exists():
            url=f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}'
            tmp=path.with_suffix('.part')
            subprocess.run(['curl','-fsSL','--retry','4','--connect-timeout','30','-C','-','-o',str(tmp),url],check=True)
            if digest(tmp)!=expected:
                raise ValueError(f'Hachage incorrect : {name}')
            tmp.rename(path)
        if digest(path)!=expected:
            raise ValueError(f'Modèle local incompatible : {name}')


def encode(texts: list[str], out) -> dict:
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    fetch()
    tok=Tokenizer.from_file(str(CACHE/'tokenizer.json'))
    tok.enable_truncation(128)
    tok.enable_padding(pad_id=tok.token_to_id('<pad>') or 0)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    opt.inter_op_num_threads=1
    ses=ort.InferenceSession(str(CACHE/'model_quint8_avx2.onnx'),opt,providers=['CPUExecutionProvider'])
    idx=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    result=np.empty((len(idx),384),dtype=np.float32)
    for i in range(0,len(idx),16):
        chunk=idx[i:i+16]
        batch=tok.encode_batch([texts[j] for j in chunk])
        values={name:np.array([getattr(row,key) for row in batch],dtype=np.int64) for name,key in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
        outputs=ses.run(None,{f.name:values[f.name] for f in ses.get_inputs()})[0]
        mask=values['attention_mask'][...,None]
        result[chunk]=(outputs*mask).sum(1)/mask.sum(1)
        if i%1024==0:
            print('MiniLM',i,len(texts),flush=True)
    assert np.isfinite(result).all()
    np.save(out,result)
    return dict(model=MODEL,revision=REV,license='Apache-2.0',sha256=digest(out),files=SIGNED,shape=list(result.shape),dtype='float32')


if __name__=='__main__':
    fetch()
    print(json.dumps(SIGNED))
