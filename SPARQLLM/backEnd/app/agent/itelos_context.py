"""Deterministic iTelos context preparation from CQ, OWL and VoID data."""

import json
import os
import re

import rdflib
from rdflib.namespace import OWL, RDF, RDFS

try:
    from ..config import TELEOLOGY_PATH
except ImportError:
    from config import TELEOLOGY_PATH


KG_NAMESPACE = "http://www.semanticweb.org/KG-SFT#"
SFT_TERM = re.compile(r"\bsft:([A-Za-z_][\w-]*)")
SELECT_RE = re.compile(r"\bSELECT\s+(.*?)\s+WHERE\b", re.IGNORECASE | re.DOTALL)
VARIABLE_RE = re.compile(r"\?(\w+)")
GENERIC_TOKENS = {
    "has", "have", "get", "with", "from", "that", "this", "what", "which",
    "where", "when", "the", "and", "for", "are", "does", "can", "perche",
    "quali", "quale", "dove", "sono", "degli", "delle", "della", "dello",
    "dell", "che", "per", "con", "nel", "nella", "negli", "nelle", "alla",
    "dai", "dalle", "come", "impianti", "impianto",
}


def _tokens(value: str) -> set[str]:
    value = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(value))
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9]+", value)
        if len(token) > 2 and token.lower() not in GENERIC_TOKENS
    }


def _local(uri) -> str:
    text = str(uri)
    return text.split("#")[-1].rsplit("/", 1)[-1]


def _semantic_name(uri) -> str:
    local = _local(uri)
    return f"sft:{local}" if str(uri).startswith(KG_NAMESPACE) else local


def _query_terms(query: str) -> list[str]:
    return sorted({f"sft:{term}" for term in SFT_TERM.findall(query)})


def _term_kind(resource, graph: rdflib.Graph) -> str:
    if (resource, RDF.type, OWL.Class) in graph or (resource, RDF.type, RDFS.Class) in graph:
        return "class"
    if (resource, RDF.type, OWL.ObjectProperty) in graph:
        return "object_property"
    if (resource, RDF.type, OWL.DatatypeProperty) in graph:
        return "datatype_property"
    return "property"


def _describe_term(resource, graph: rdflib.Graph) -> dict:
    return {
        "term": f"sft:{_local(resource)}",
        "kind": _term_kind(resource, graph),
        "labels": sorted({str(value) for value in graph.objects(resource, RDFS.label)}),
        "domain": sorted({_semantic_name(value) for value in graph.objects(resource, RDFS.domain)}),
        "range": sorted({_semantic_name(value) for value in graph.objects(resource, RDFS.range)}),
    }


def define_purpose(user_question: str, examples: list[dict]) -> dict:
    """Represent the request's purpose through the retrieved CQ evidence."""
    candidates = []
    for index, example in enumerate(examples, 1):
        query = example.get("query", "")
        select_match = SELECT_RE.search(query)
        projected = sorted(set(VARIABLE_RE.findall(select_match.group(1)))) if select_match else []
        terms = _query_terms(query)
        if re.search(r"\bASK\b", query, re.IGNORECASE):
            query_form = "boolean"
        elif re.search(r"\bCOUNT\s*\(", query, re.IGNORECASE):
            query_form = "count"
        else:
            query_form = "select"
        candidates.append({
            "rank": index,
            "cq": example.get("question", ""),
            "keywords": example.get("keywords", ""),
            "query_form": query_form,
            "query_terms": terms,
            "projected_variables": projected,
        })
    return {"request": user_question, "cq_candidates": candidates}


def define_language(
    user_question: str,
    purpose: dict,
    ontology: rdflib.Graph,
) -> dict:
    """Find OWL terms anchored in the request or the highest-ranked CQ query."""
    request_tokens = _tokens(user_question)
    primary_terms = set(purpose["cq_candidates"][0]["query_terms"]) if purpose["cq_candidates"] else set()

    resources = set()
    for rdf_type in (OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property):
        resources.update(ontology.subjects(RDF.type, rdf_type))

    matched = []
    for resource in sorted(resources, key=lambda item: _local(item)):
        if not str(resource).startswith(KG_NAMESPACE):
            continue
        term = f"sft:{_local(resource)}"
        description = _describe_term(resource, ontology)
        lexical_tokens = _tokens(_local(resource))
        for label in description["labels"]:
            lexical_tokens.update(_tokens(label))
        is_class = description["kind"] == "class"
        if term in primary_terms or (is_class and any(
            term in candidate["query_terms"] for candidate in purpose["cq_candidates"]
        )):
            source = "cq"
        elif lexical_tokens.intersection(request_tokens):
            source = "request"
        else:
            continue
        description["matched_from"] = source
        matched.append(description)
    return {"matched_terms": matched}


def define_knowledge(purpose: dict, language: dict) -> dict:
    """Describe information needs and ontology relations evidenced by the CQs."""
    matched_by_name = {
        term["term"]: term
        for term in language["matched_terms"]
    }
    cq_evidence = []
    used_terms = set(matched_by_name)
    projected_variables = set()
    for candidate in purpose["cq_candidates"]:
        terms = [term for term in candidate["query_terms"] if term in matched_by_name]
        if not terms:
            continue
        used_terms.update(terms)
        projected_variables.update(candidate["projected_variables"])
        cq_evidence.append({"cq": candidate["cq"], "terms": terms})

    required_terms = [matched_by_name[name] for name in sorted(used_terms)]
    required_classes = {
        term["term"]
        for term in required_terms
        if term["kind"] == "class"
    }
    object_properties = []
    data_properties = []
    for term in required_terms:
        if term["kind"] == "object_property":
            object_properties.append(term["term"])
            required_classes.update(value for value in term["domain"] if value.startswith("sft:"))
            required_classes.update(value for value in term["range"] if value.startswith("sft:"))
        elif term["kind"] == "datatype_property":
            data_properties.append(term["term"])
            required_classes.update(value for value in term["domain"] if value.startswith("sft:"))

    return {
        "required_terms": required_terms,
        "candidate_entities": sorted(required_classes),
        "candidate_relations": sorted(object_properties),
        "candidate_attributes": sorted(data_properties),
        "answer_variables_from_cqs": sorted(projected_variables),
        "cq_evidence": cq_evidence,
    }


def define_entities(knowledge: dict, void_schema: dict) -> dict:
    """Resolve OWL concepts to the classes and properties exposed by VoID."""
    void_classes = {info["name"]: info for info in void_schema.values()}
    void_properties = {}
    for class_info in void_schema.values():
        for prop_info in class_info["properties"].values():
            void_properties.setdefault(prop_info["name"], []).append({
                "domain_class": class_info["name"],
                "range": prop_info["range"],
            })

    mapped = []
    unsupported = []
    for term in knowledge["required_terms"]:
        name = term["term"].split(":", 1)[-1]
        if term["kind"] == "class" and name in void_classes:
            mapped.append({**term, "void_class": name})
        elif term["kind"] != "class" and name in void_properties:
            mapped.append({**term, "void_property_mappings": void_properties[name]})
        else:
            unsupported.append(term["term"])

    mapped_class_names = {
        item["term"].split(":", 1)[-1]
        for item in mapped
        if item.get("kind") == "class"
    }
    for class_term in knowledge["candidate_entities"]:
        name = class_term.split(":", 1)[-1]
        if name in mapped_class_names:
            continue
        if name in void_classes:
            mapped.append({"term": class_term, "kind": "class", "void_class": name})
            mapped_class_names.add(name)
        else:
            unsupported.append(class_term)

    return {"mapped_terms": mapped, "unsupported_terms": sorted(set(unsupported))}


def build_itelos_context(user_question: str, examples: list[dict], void_schema: dict) -> str:
    """Run Purpose, Language, Knowledge and Entity preparation without LLM calls."""
    if not os.path.exists(TELEOLOGY_PATH):
        raise FileNotFoundError(f"Teleontologia non trovata: {TELEOLOGY_PATH}")
    ontology = rdflib.Graph()
    ontology.parse(TELEOLOGY_PATH)

    purpose = define_purpose(user_question, examples)
    language = define_language(user_question, purpose, ontology)
    knowledge = define_knowledge(purpose, language)
    entities = define_entities(knowledge, void_schema)

    return json.dumps({
        "purpose_definition": purpose,
        "language_definition": language,
        "knowledge_definition": knowledge,
        "entity_definition": entities,
    }, ensure_ascii=False, indent=2)
