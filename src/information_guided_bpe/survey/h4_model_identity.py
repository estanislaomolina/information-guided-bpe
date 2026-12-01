"""Comprobar versiones y pesos externos H4 antes de inferencia reproducible."""
import importlib.metadata
import json
from pathlib import Path
from .dolma_disk import sha


def verify(root:Path,*,language=True):
    expected=json.loads((Path(root)/'docs/datos/h4_real_model_preparation_v1_manifest.json').read_text())
    names=['spacy','en-core-web-sm','numpy']+(['lingua-language-detector'] if language else [])
    for name in names:
        if importlib.metadata.version(name)!=expected['versions'][name]:
            raise ValueError(f'Versión externa H4 incompatible: {name}')
    model=Path(importlib.metadata.distribution('en-core-web-sm').locate_file('en_core_web_sm'))
    for relative,digest in expected['ner_model_sha256'].items():
        if sha(model/relative)!=digest:raise ValueError(f'Peso/configuración NER alterado: {relative}')
    if language:
        model=Path(importlib.metadata.distribution('lingua-language-detector').locate_file('lingua'))
        for relative,digest in expected['lingua_binary_sha256'].items():
            if sha(model/relative)!=digest:raise ValueError('Binario LID incompatible')
    return dict(status='external_models_verified',versions={name:expected['versions'][name] for name in names},gpu_used=False)
