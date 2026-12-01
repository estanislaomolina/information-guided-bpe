"""Preparar modelos reales y anotación ciega H4, sin fingir validación de calidad.

Solo desarrollo y un prefijo train para medir funcionamiento/frecuencias. La
frecuencia de la muestra NO equivale a la del corpus completo. Las predicciones
se guardan separadas de las plantillas gold para evitar autovalidación.
"""
from __future__ import annotations
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import time
from . import detectors
from .io import read_documents_prefix, document_exposure, iter_documents
from .scale_run import file_sha256


def prepare(root: Path, output: Path, config: dict) -> dict:
    import spacy
    import en_core_web_sm
    import lingua
    from lingua import Language, LanguageDetectorBuilder
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Usar salida nueva; no sobrescribir anotaciones ni predicciones')
    output.mkdir(parents=True)
    started=time.perf_counter()
    expected={'spacy':config['ner']['spacy_version'],'en-core-web-sm':config['ner']['version'],
              'lingua-language-detector':config['language']['version']}
    if any(importlib.metadata.version(name)!=version for name,version in expected.items()):
        raise ValueError('Entorno de detectores distinto del protocolo de preparación')
    nlp=spacy.load(config['ner']['model'],disable=['tagger','parser','attribute_ruler','lemmatizer'])
    recognizer=detectors.spacy_recognizer(nlp)
    language_detector=LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()
    classifier=detectors.lingua_classifier(language_detector)
    ner=detectors.entities(recognizer,config['ner']['labels'])
    foreign=detectors.foreign_language(classifier,min_confidence=config['language']['min_confidence'],min_chars=config['language']['min_chars'])
    # Elegir por hash/grupo ANTES de predecir, siempre sobre desarrollo identificado.
    candidates=[];seen=set()
    path=root/config['development']['path']
    for index,line in enumerate(path.open()):
        row=json.loads(line);group=str(row['group'])
        if group in seen:continue
        seen.add(group)
        key=hashlib.sha256(f"{config['development']['seed']}|{group}".encode()).hexdigest()
        text=row['texts']['en'][:config['development']['max_chars_per_document']]
        candidates.append((key,index,group,text))
    chosen=sorted(candidates)[:config['development']['documents']]
    template=[];predictions=[];counts=Counter()
    for key,index,group,text in chosen:
        template.append(dict(id=key,source_line=index,group=group,text=text,named_entities_gold=None,
                             language_segments_gold=None,annotation_status='pending_independent_annotation'))
        entities=ner(text);languages=foreign(text)
        detectors.check_spans(text,entities);detectors.check_spans(text,languages)
        predictions.append(dict(id=key,ner_spans_bytes=entities,foreign_spans_bytes=languages))
        counts['entity_spans']+=len(entities);counts['foreign_spans']+=len(languages)
        for start,end in detectors.segments(text,config['language']['min_chars']):
            lang,confidence=classifier(text[start:end]);counts['segments']+=1
            counts['low_confidence_abstentions']+=int(confidence<config['language']['min_confidence'] or lang=='und')
    for name,rows in [('annotations_template.jsonl',template),('predictions_not_gold.jsonl',predictions)]:
        (output/name).write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    train,groups,_=read_documents_prefix(root/config['frequency']['train_path'],'en',config['frequency']['probe_max_bytes'])
    freq=detectors.count_entities(recognizer,train,config['ner']['labels'])
    (output/'train_prefix_entity_counts.json').write_text(json.dumps(freq,ensure_ascii=False)+'\n')
    # Casos funcionales con modelos reales; no son un corpus de validación gold.
    fixtures=['Barack Obama visited New York in 2026.','José Álvarez works in London.','La investigación compara entidades y fragmentos escritos en otros idiomas.','English words followed by Ελληνικά and 中文.','🙂áβ','', 'xqzv qzxv zqxv qxzv qzxv']
    for text in fixtures:
        detectors.check_spans(text,ner(text));detectors.check_spans(text,foreign(text))
    model_root=Path(en_core_web_sm.__file__).parent
    identity={str(p.relative_to(model_root)):file_sha256(p) for p in sorted(model_root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    result=dict(format='h4_real_model_preparation_v1',status='implemented_executed_not_quality_validated',
      versions={p:importlib.metadata.version(p) for p in ('spacy','en-core-web-sm','lingua-language-detector','numpy')},
      ner_model_sha256=identity,lingua_binary_sha256={str(p.relative_to(Path(lingua.__file__).parent)):file_sha256(p) for p in sorted(Path(lingua.__file__).parent.rglob('*')) if p.is_file() and p.suffix=='.so'},ner_license=nlp.meta['license'],config=config,
      language_support=sorted(l.iso_code_639_1.name.lower() for l in Language.all()),
      development_manifest_sha256=file_sha256(root/'docs/datos/dolma_scale_main_v1_manifest.json'),
      development_file_sha256=file_sha256(path),sample_documents=len(template),sample_groups=len({r['group'] for r in template}),
      sample_text_bytes=sum(len(r['text'].encode()) for r in template),
      annotations_sha256=file_sha256(output/'annotations_template.jsonl'),predictions_sha256=file_sha256(output/'predictions_not_gold.jsonl'),
      observed_predictions=dict(counts),functional_cases=len(fixtures),train_frequency_probe=document_exposure(train,groups),
      observed_entity_types_in_train_probe=len(freq),full_train_entity_frequency_completed=False,
      independently_annotated_documents=0,quality=None,predictive_test_opened=False,gpu_used=False,
      seconds=time.perf_counter()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
      limitations=['Predictions are not annotations; no precision/recall claim','English NER cannot certify entities in other languages',
                  'Confidence is not calibrated probability; fixed thresholds unvalidated','Frequency probe not full train; cannot call full-corpus rare entities yet',
                  '64 hash-selected document excerpts do not ensure enough positives for every category'])
    (output/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result
