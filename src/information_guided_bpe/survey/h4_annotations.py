"""Verificar anotaciones independientes y medir detectores H4 en desarrollo.

Rechaza plantillas pendientes antes de cargar modelos. Textos/IDs/grupos deben
coincidir exactamente con la muestra fijada; no acepta predicciones como gold.
La procedencia de quien anota/revisa debe aportarse explícitamente, no se inventa.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from . import detectors
from .categories import _char_to_byte
from .dolma_disk import sha


def load_validated(template:Path,annotations:Path):
    expected=[json.loads(line) for line in Path(template).open() if line.strip()]
    supplied=[json.loads(line) for line in Path(annotations).open() if line.strip()]
    if len({r['id'] for r in supplied})!=len(supplied):raise ValueError('IDs de anotación duplicados')
    if {r['id'] for r in supplied}!={r['id'] for r in expected}:raise ValueError('La anotación no cubre exactamente la muestra fijada')
    by={r['id']:r for r in supplied};ordered=[]
    for original in expected:
        row=by[original['id']]
        if any(row[k]!=original[k] for k in ('text','group','source_line')):raise ValueError('Texto/grupo/origen alterado respecto de plantilla')
        if row.get('annotation_status')!='independently_reviewed':raise ValueError('Anotación independiente/revisión pendiente')
        if not isinstance(row.get('annotator'),str) or not row['annotator'].strip() or not isinstance(row.get('reviewer'),str) or not row['reviewer'].strip():
            raise ValueError('Registrar procedencia real de anotador y revisor')
        if row.get('annotation_method') not in ('manual_independent','external_independent_reference'):
            raise ValueError('No se aceptan predicciones automáticas propias como gold')
        if any(not isinstance(row.get(k),list) for k in ('named_entities_gold','language_segments_gold')):
            raise ValueError('Gold null significa pendiente, no ausencia de entidades')
        offsets=_char_to_byte(row['text']);length=len(row['text'])
        converted={}
        for key in ('named_entities_gold','language_segments_gold'):
            spans=[]
            for entry in row[key]:
                start,end=entry['start_char'],entry['end_char']
                if type(start) is not int or type(end) is not int or not 0<=start<end<=length:
                    raise ValueError('Rango de caracteres inválido')
                label=entry.get('label') if key=='named_entities_gold' else entry.get('language')
                if not isinstance(label,str) or not label.strip():raise ValueError('Falta etiqueta de entidad/idioma')
                if key=='language_segments_gold' and label not in ('und','mixed') and not (len(label)==2 and label.isascii() and label.isalpha() and label.islower()):
                    raise ValueError('Idioma debe ser ISO639-1 o und/mixed')
                spans.append((offsets[start],offsets[end],label))
            # NER anidado se une para métrica binaria; idiomas no pueden solaparse.
            if key=='language_segments_gold':detectors.check_spans(row['text'],[(s,e) for s,e,label in spans])
            converted[key]=spans
        ordered.append({**row,'gold_bytes':converted})
    return ordered


def _metrics(predicted,gold,mask):
    tp=int(np.sum(predicted&gold&mask));fp=int(np.sum(predicted&~gold&mask));fn=int(np.sum(~predicted&gold&mask))
    return tp,fp,fn


def _summary(counts):
    tp,fp,fn=counts;p=tp/(tp+fp) if tp+fp else None;r=tp/(tp+fn) if tp+fn else None
    f=(2*p*r/(p+r) if p+r else 0.) if p is not None and r is not None else None
    return dict(tp_bytes=tp,fp_bytes=fp,fn_bytes=fn,precision=p,recall=r,f1=f,gold_bytes=tp+fn)


def score(template:Path,annotations:Path,output:Path,config:dict):
    if 'expected_template_sha256' not in config or sha(template)!=config['expected_template_sha256']:
        raise ValueError('Plantilla distinta de la muestra fijada')
    rows=load_validated(template,annotations) # Fallar antes de modelos si falta gold.
    import spacy
    from lingua import LanguageDetectorBuilder
    nlp=spacy.load(config['ner']['model'],disable=['tagger','parser','attribute_ruler','lemmatizer'])
    ner=detectors.entities(detectors.spacy_recognizer(nlp),config['ner']['labels'])
    lid=detectors.lingua_classifier(LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build())
    foreign=detectors.foreign_language(lid,min_confidence=config['language']['min_confidence'],min_chars=config['language']['min_chars'])
    total_ner=np.zeros(3,dtype=np.int64);total_lid=total_ner.copy();covered=total=unknown=0
    for row in rows:
        text=row['text'];n=len(text.encode());total+=n
        p,g,mask=np.zeros(n,bool),np.zeros(n,bool),np.ones(n,bool)
        for s,e in ner(text):p[s:e]=True
        for s,e,label in row['gold_bytes']['named_entities_gold']:g[s:e]=True
        total_ner+=_metrics(p,g,mask)
        p[:]=False;g[:]=False;mask[:]=False
        for s,e in foreign(text):p[s:e]=True
        for s,e,language in row['gold_bytes']['language_segments_gold']:
            if language in ('und','mixed'):unknown+=e-s;continue
            mask[s:e]=True
            if language!='en':g[s:e]=True
        covered+=int(mask.sum());total_lid+=_metrics(p,g,mask)
    ner_result=_summary(tuple(map(int,total_ner)));lid_result=_summary(tuple(map(int,total_lid)))
    quality=config['quality'];pmin=quality['min_precision_proposed'];rmin=quality['min_recall_proposed'];support=quality['minimum_positive_gold_bytes_proposed']
    accepted=lambda row:row['precision'] is not None and row['recall'] is not None and row['precision']>=pmin and row['recall']>=rmin and row['gold_bytes']>=support
    sufficient=len(rows)>=quality['minimum_annotated_documents_proposed'] and covered/total>=.9
    result=dict(format='h4_independent_development_quality_v1',documents=len(rows),template_sha256=sha(template),annotations_sha256=sha(annotations),
                NER=ner_result,LID=lid_result,language_scorable_byte_share=covered/total,unknown_or_mixed_bytes_excluded=unknown,
                sufficient_documents_and_language_coverage=sufficient,passes_quality_floor=bool(sufficient and accepted(ner_result) and accepted(lid_result)),
                full_train_frequency_still_required=True,predictive_test_opened=False,gpu_used=False)
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result
