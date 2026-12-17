# Deterministic iTelos context preparation from CQ, OWL and VoID data.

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


def _select_scope_candidates(candidates: list[dict], max_candidates: int = 3) -> list[dict]:
    #Add CQ profiles only when they contribute distinct lexical evidence and terms
    if not candidates:
        return []

    selected = [candidates[0]]
    covered_profile_terms = set(candidates[0]["profile_terms"] or candidates[0]["query_terms"])
    covered_evidence = set(candidates[0].get("retrieval_specific_matches", []))

    for candidate in candidates[1:]:
        if len(selected) >= max_candidates:
            break
        evidence = set(candidate.get("retrieval_specific_matches", []))
        new_evidence = evidence - covered_evidence
        profile_terms = set(candidate["profile_terms"] or candidate["query_terms"])
        new_properties = {
            term for term in profile_terms - covered_profile_terms
            if term.rsplit(":", 1)[-1].startswith("has_")
        }
        # A second CQ must have a distinct, query-specific match and contribute a property that is absent from the scope already selected.
        if not new_evidence or not new_properties:
            continue
        selected.append(candidate)
        covered_profile_terms.update(profile_terms)
        covered_evidence.update(evidence)

    return selected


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
    #Represent the request's purpose through the retrieved CQ evidence
    candidates = []
    for index, example in enumerate(examples, 1):
        query = example.get("query", "")
        select_match = SELECT_RE.search(query)
        projected = sorted(set(VARIABLE_RE.findall(select_match.group(1)))) if select_match else []
        profile = example.get("intent_profile", "")
        query_terms = _query_terms(query)
        profile_terms = _query_terms(profile)
        terms = sorted(set(query_terms).union(profile_terms))
        if re.search(r"\bASK\b", query, re.IGNORECASE):
            query_form = "boolean"
        elif re.search(r"\bCOUNT\s*\(", query, re.IGNORECASE):
            query_form = "count"
        else:
            query_form = "select"
        candidates.append({
            "rank": index,
            "id": example.get("id", ""),
            "cq": example.get("question", ""),
            "keywords": example.get("keywords", ""),
            "intent_profile": profile,
            "profile_terms": profile_terms,
            "retrieval_score": example.get("retrieval_score", 0.0),
            "retrieval_matches": example.get("retrieval_matches", []),
            "retrieval_specific_matches": example.get("retrieval_specific_matches", []),
            "answerability": example.get("answerability", ""),
            "query_status": example.get("query_status", ""),
            "include_in_few_shot": example.get("include_in_few_shot", bool(query)),
            "limitation": example.get("limitation", ""),
            "supported_reformulation": example.get("supported_reformulation", ""),
            "query_form": query_form,
            "query_terms": terms,
            "projected_variables": projected,
        })
    active_candidates = _select_scope_candidates(candidates)
    return {
        "request": user_question,
        "cq_candidates": candidates,
        "active_cq_candidates": active_candidates,
    }


def define_language(
    user_question: str,
    purpose: dict,
    ontology: rdflib.Graph,
) -> dict:
    #Resolve the best CQ profile to OWL terms and keep other CQ profiles out of scope."""
    request_tokens = _tokens(user_question)
    active_candidates = purpose["active_cq_candidates"]
    primary = active_candidates[0] if active_candidates else None
    primary_terms = set().union(*(
        set(candidate["profile_terms"] or candidate["query_terms"])
        for candidate in active_candidates
    )) if active_candidates else set()
    # If retrieval found a CQ profile, its explicit ontology terms are the scope.
    use_request_fallback = not primary_terms
    profiled_targets = set()
    for candidate in active_candidates:
        for local_name in re.findall(r"\bsft:([A-Za-z_][\w-]*)", candidate.get("intent_profile", "")):
            resource = rdflib.URIRef(f"{KG_NAMESPACE}{local_name}")
            if (resource, RDF.type, OWL.Class) in ontology or (resource, RDF.type, RDFS.Class) in ontology:
                profiled_targets.add(f"sft:{local_name}")

    resources = set()
    for rdf_type in (OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property):
        resources.update(ontology.subjects(RDF.type, rdf_type))

    matched = []
    for resource in sorted(resources, key=lambda item: _local(item)):
        if not str(resource).startswith(KG_NAMESPACE):
            continue
        term = f"sft:{_local(resource)}"
        description = _describe_term(resource, ontology)
        if description["kind"] in {"object_property", "datatype_property", "property"} and profiled_targets:
            description["domain"] = [value for value in description["domain"] if value in profiled_targets]
        lexical_tokens = _tokens(_local(resource))
        for label in description["labels"]:
            lexical_tokens.update(_tokens(label))
        if term in primary_terms:
            source = "cq"
        elif use_request_fallback and lexical_tokens.intersection(request_tokens):
            source = "request"
        else:
            continue
        description["matched_from"] = source
        matched.append(description)
    return {
        "matched_terms": matched,
        "active_cq_ids": [candidate["id"] for candidate in active_candidates] if primary_terms else [],
        "active_cq": "; ".join(candidate["cq"] for candidate in active_candidates) if primary_terms else "",
    }


def define_knowledge(purpose: dict, language: dict) -> dict:
    #Describe information needs and ontology relations evidenced by the CQs.
    matched_by_name = {
        term["term"]: term
        for term in language["matched_terms"]
    }
    cq_evidence = []
    used_terms = set(matched_by_name)
    projected_variables = set()
    for candidate in purpose["cq_candidates"]:
        if language["active_cq_ids"] and candidate["id"] not in language["active_cq_ids"]:
            continue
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
    profiled_targets = set()
    if purpose["active_cq_candidates"]:
        profiled_targets = {
            term
            for candidate in purpose["active_cq_candidates"]
            for term in candidate["profile_terms"]
            if any(item["term"] == term and item["kind"] == "class" for item in required_terms)
        }
    object_properties = []
    data_properties = []
    for term in required_terms:
        if term["kind"] == "object_property":
            object_properties.append(term["term"])
            domains = {value for value in term["domain"] if value.startswith("sft:")}
            required_classes.update(domains.intersection(profiled_targets) if profiled_targets else domains)
            required_classes.update(value for value in term["range"] if value.startswith("sft:"))
        elif term["kind"] == "datatype_property":
            data_properties.append(term["term"])

    return {
        "active_cq": language.get("active_cq", ""),
        "required_terms": required_terms,
        "candidate_entities": sorted(required_classes),
        "candidate_relations": sorted(object_properties),
        "candidate_attributes": sorted(data_properties),
        "answer_variables_from_cqs": sorted(projected_variables),
        "cq_evidence": cq_evidence,
    }


def define_entities(knowledge: dict, void_schema: dict) -> dict:
    #Resolve OWL concepts to the classes and properties exposed by VoID.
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
            relevant_domains = set(knowledge["candidate_entities"])
            mappings = [
                mapping for mapping in void_properties[name]
                if f"sft:{mapping['domain_class']}" in relevant_domains
            ]
            if mappings:
                mapped.append({**term, "void_property_mappings": mappings})
            else:
                unsupported.append(term["term"])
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


def _md_value(value: str) -> str:
    #Keep user or CQ text on one Markdown line and escape table/list separators
    return " ".join(str(value).replace("|", "\\|").split())


def _md_terms(values: list[str]) -> str:
    return ", ".join(f"`{value}`" for value in values) if values else "nessuno"


def render_itelos_markdown(purpose: dict, language: dict, knowledge: dict, entities: dict) -> str:
    #Render the four precomputed iTelos stages as Markdown
    lines = ["## Purpose Definition", f"Richiesta: {_md_value(purpose['request'])}", "CQ recuperate:"]
    if purpose["cq_candidates"]:
        for candidate in purpose["cq_candidates"]:
            lines.extend([
                f"- **CQ {candidate['rank']}**: {_md_value(candidate['cq'])}",
                f"  - Rilevanza BM25: `{candidate['retrieval_score']:.3f}`; termini corrispondenti: {_md_terms(candidate['retrieval_matches'])}",
                f"  - Termini specifici: {_md_terms(candidate['retrieval_specific_matches'])}",
                f"  - Profilo d'intento: {_md_value(candidate['intent_profile']) if candidate['intent_profile'] else 'non annotato'}",
                f"  - Termini del profilo: {_md_terms(candidate['profile_terms'])}",
                f"  - Uso nello scope: `{'attivo' if candidate in purpose['active_cq_candidates'] else 'solo riferimento'}`",
                f"  - Supporto: `{candidate['answerability'] or 'not_annotated'}`; stato query: `{candidate['query_status'] or 'not_annotated'}`; few-shot: `{candidate['include_in_few_shot']}`",
                f"  - Forma query: `{candidate['query_form']}`; variabili restituite: {_md_terms(candidate['projected_variables'])}",
                f"  - Termini della query CQ: {_md_terms(candidate['query_terms'])}",
            ])
            if candidate["limitation"]:
                lines.append(f"  - Limite: {_md_value(candidate['limitation'])}")
            if candidate["supported_reformulation"]:
                lines.append(f"  - Riformulazione supportata: {_md_value(candidate['supported_reformulation'])}")
    else:
        lines.append("- Nessuna CQ recuperata.")

    lines.extend(["", "## Language Definition", "Termini OWL candidati:"])
    if language["matched_terms"]:
        for term in language["matched_terms"]:
            detail = f"- **`{term['term']}`** ({term['kind']}; origine: {term['matched_from']})"
            if term["labels"]:
                detail += f" — label: {', '.join(_md_value(label) for label in term['labels'])}"
            if term["domain"]:
                detail += f"; domain: {_md_terms(term['domain'])}"
            if term["range"]:
                detail += f"; range: {_md_terms(term['range'])}"
            lines.append(detail)
    else:
        lines.append("- Nessun termine OWL candidato trovato.")

    lines.extend([
        "", "## Knowledge Definition",
        f"- CQ di riferimento nello scope: {_md_value(knowledge['active_cq']) if knowledge['active_cq'] else 'nessuna'}",
        f"- Entità candidate: {_md_terms(knowledge['candidate_entities'])}",
        f"- Relazioni candidate: {_md_terms(knowledge['candidate_relations'])}",
        f"- Attributi candidati: {_md_terms(knowledge['candidate_attributes'])}",
        f"- Variabili di risposta suggerite dalle CQ: {_md_terms(knowledge['answer_variables_from_cqs'])}",
        "- Evidenza CQ:",
    ])
    if knowledge["cq_evidence"]:
        for evidence in knowledge["cq_evidence"]:
            lines.append(f"  - {_md_value(evidence['cq'])}: {_md_terms(evidence['terms'])}")
    else:
        lines.append("  - Nessuna corrispondenza diretta con i termini OWL candidati.")

    lines.extend(["", "## Entity Definition", "Mapping VoID ammessi:"])
    if entities["mapped_terms"]:
        for term in entities["mapped_terms"]:
            if term["kind"] == "class":
                lines.append(f"- **`{term['term']}`** → classe VoID `{term['void_class']}`")
            else:
                mappings = "; ".join(
                    f"domain `{mapping['domain_class']}`, range {_md_terms(mapping['range'])}"
                    for mapping in term["void_property_mappings"]
                )
                lines.append(f"- **`{term['term']}`** ({term['kind']}) → proprietà VoID; {mappings}")
    else:
        lines.append("- Nessun mapping disponibile.")
    lines.append(f"- Termini senza mapping VoID: {_md_terms(entities['unsupported_terms'])}")
    return "\n".join(lines)


def build_itelos_context(user_question: str, examples: list[dict], void_schema: dict) -> str:
    #Run Purpose, Language, Knowledge and Entity preparation
    if not os.path.exists(TELEOLOGY_PATH):
        raise FileNotFoundError(f"Teleontologia non trovata: {TELEOLOGY_PATH}")
    ontology = rdflib.Graph()
    ontology.parse(TELEOLOGY_PATH)

    purpose = define_purpose(user_question, examples)
    language = define_language(user_question, purpose, ontology)
    knowledge = define_knowledge(purpose, language)
    entities = define_entities(knowledge, void_schema)
    return render_itelos_markdown(purpose, language, knowledge, entities)
