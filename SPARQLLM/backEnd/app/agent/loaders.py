import os
import sys
import rdflib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import EXAMPLES_PATH, VOID_PATH

# Load the CQs for retrieval and make only the allowed queries available as few-shot.
def load_examples(file_path: str = EXAMPLES_PATH) -> list[dict]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File degli esempi non trovato in: {file_path}")

    g = rdflib.Graph()
    g.parse(file_path, format="turtle")

    query = """
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX sh: <http://www.w3.org/ns/shacl#>
    PREFIX schema: <https://schema.org/>
    PREFIX pipeline: <urn:sparqllm:metadata:>

    SELECT ?cq ?comment ?select ?keywords ?answerability ?queryStatus ?includeInFewShot ?limitation ?reformulation ?intentProfile WHERE {
        ?cq rdfs:comment ?comment .
        OPTIONAL {
            ?cq a sh:SPARQLExecutable ;
                sh:select ?select .
        }
        OPTIONAL { ?cq schema:keywords ?keywords }
        OPTIONAL { ?cq pipeline:answerability ?answerability }
        OPTIONAL { ?cq pipeline:queryStatus ?queryStatus }
        OPTIONAL { ?cq pipeline:includeInFewShot ?includeInFewShot }
        OPTIONAL { ?cq pipeline:limitation ?limitation }
        OPTIONAL { ?cq pipeline:supportedReformulation ?reformulation }
        OPTIONAL { ?cq pipeline:intentProfile ?intentProfile }
    }
    ORDER BY ?cq
    """

    results = []
    for row in g.query(query):
        cq_uri, comment_value, query_value, keywords_value = row[0], row[1], row[2], row[3]
        answerability_value, query_status_value, include_value = row[4], row[5], row[6]
        limitation_value, reformulation_value, intent_profile_value = row[7], row[8], row[9]
        comment = str(comment_value)
        stored_query = str(query_value) if query_value else ""
        keywords = str(keywords_value) if keywords_value else ""
        if include_value is None:
            include_in_few_shot = bool(stored_query)
        else:
            include_in_few_shot = bool(include_value.toPython()) and bool(stored_query)

        # A query excluded from examples must not leak into iTelos CQ analysis.
        usable_query = stored_query if include_in_few_shot else ""
        
        # Clean the comments to avoid warning notes on the join
        clean_comment = comment.split("(NOTE:")[0].strip()

        results.append({
            "id": str(cq_uri),
            "question": clean_comment,
            "query": usable_query,
            "keywords": keywords,
            "answerability": str(answerability_value) if answerability_value else "",
            "query_status": str(query_status_value) if query_status_value else "",
            "include_in_few_shot": include_in_few_shot,
            "limitation": str(limitation_value) if limitation_value else "",
            "supported_reformulation": str(reformulation_value) if reformulation_value else "",
            "intent_profile": str(intent_profile_value) if intent_profile_value else "",
        })
    return results

#Loads the classes, their properties and the range of each property
def load_void_schema(file_path: str = VOID_PATH) -> dict:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File VoID non trovato in: {file_path}")

    g = rdflib.Graph()
    g.parse(file_path, format="turtle")

    KG_URI = "http://www.semanticweb.org/KG-SFT#"

    classes_query = f"""
    PREFIX void: <http://rdfs.org/ns/void#>
    SELECT DISTINCT ?class ?entities WHERE {{
        ?partition void:class ?class ;
                void:entities ?entities .
        FILTER(STRSTARTS(STR(?class), "{KG_URI}"))
    }}
    """
    
    classes = {}
    for row in g.query(classes_query):
        cls_uri = str(row[0])
        cls_name = cls_uri.split("#")[-1] if "#" in cls_uri else cls_uri.split("/")[-1]
        classes[cls_uri] = {
            "name": cls_name,
            "entities": int(row[1]),
            "properties": {}
        }

    #Returns a dictionary of classes with their properties and ranges
    def short(uri: str) -> str:
        return uri.split("#")[-1] if "#" in uri else uri.split("/")[-1]
    
    props_query = """
        PREFIX void: <http://rdfs.org/ns/void#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?class ?property ?range WHERE {
            ?classPartition void:class ?class ;
                            void:propertyPartition ?propPartition .
            ?propPartition void:property ?property .
            OPTIONAL { ?propPartition rdfs:range ?range }
        }
    """

    RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"

    # Process the results of the properties query
    for row in g.query(props_query):
        cls_uri = str(row[0])
        prop_uri = str(row[1])
        range_uri = str(row[2]) if row[2] else None

        if cls_uri not in classes or prop_uri == RDF_TYPE:
            continue

        if range_uri is None:
            range_type = "unknown"
        elif range_uri.startswith(KG_URI):
            range_type = f"relation to {short(range_uri)}"
        else:
            range_type = short(range_uri)   # string, langString, ...

        entry = classes[cls_uri]["properties"].setdefault(
            prop_uri, {"name": short(prop_uri), "range": []}
        )
        if range_type not in entry["range"]:
            entry["range"].append(range_type)

    return classes

#Returns a human-readable representation of the graph schema to be included in the prompt
def get_schema_context(file_path: str = VOID_PATH) -> str:
    schema_data = load_void_schema(file_path)
    
    lines = ["Ontology Schema (Classes & Properties available in KG-SFT):"]
    for cls_uri, cls_info in schema_data.items():
        lines.append(f"- Class: sft:{cls_info['name']} (instances: {cls_info['entities']})")
        for prop_uri, prop_info in cls_info["properties"].items():
            lines.append(f"  * Property: sft:{prop_info['name']} -> ({prop_info['range']})")
            
    lines.append("\nNamespace prefix for queries:")
    lines.append("PREFIX sft: <http://www.semanticweb.org/KG-SFT#>")
    lines.append("\nInstance URI Rules:")
    lines.append("All entities (SportFacility, Sport, Association, Service, Stop, Path, Route, MeanOfTransport, Athlete, Reservation, App) are identified by URIs following the pattern:")
    lines.append("  http://localhost:8080/source/{{ClassName}}/{{id}}")
    lines.append("Examples:")
    lines.append("  - Sport: <http://localhost:8080/source/Sport/tennis>, <http://localhost:8080/source/Sport/sci>")
    lines.append("  - Service: <http://localhost:8080/source/Service/3>")
    lines.append("  - SportFacility: <http://localhost:8080/source/SportFacility/101>")
    lines.append("  - Association: <http://localhost:8080/source/Association/15>")
    lines.append("  - Service: <http://localhost:8080/source/Service/3>")
    lines.append("DO NOT search for rdfs:label on entities that store their identifier directly in the URI (e.g. Sport, Association).")
    lines.append("To filter by an entity URI name, use exact URI match or STRENDS/LCASE checks on STR(?var):")
    lines.append("  * Exact URI match: ?sport_facility sft:has_sport <http://localhost:8080/source/Sport/tennis>")
    lines.append("  * String filter: FILTER(STRENDS(LCASE(STR(?sport)), '/tennis'))")
    lines.append("To extract human-readable ID from URI in SELECT clause, use:")
    lines.append("  (REPLACE(STR(?entity), \"http://localhost:8080/source/{{ClassName}}/\", \"\") AS ?id)")
    return "\n".join(lines)
