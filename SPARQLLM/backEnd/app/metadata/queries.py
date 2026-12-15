"""SPARQL templates scoped to KG-SFT instance data and vocabulary."""

KG_NAMESPACE = "http://www.semanticweb.org/KG-SFT#"
INSTANCE_NAMESPACE = "http://localhost:8080/source/"

_DATA_SUBJECT_FILTER = f'STRSTARTS(STR(?s), "{INSTANCE_NAMESPACE}")'
_SFT_CLASS_FILTER = f'STRSTARTS(STR(?class), "{KG_NAMESPACE}")'
_SFT_PROPERTY_FILTER = f'STRSTARTS(STR(?property), "{KG_NAMESPACE}")'


# Dataset statistics. Count data triples about KG-SFT instances and entities
# explicitly typed with a KG-SFT class, excluding ontology/schema resources.
TRIPLES = f"""
    SELECT (COUNT(*) AS ?count)
    WHERE {{
        ?s ?p ?o .
        FILTER({_DATA_SUBJECT_FILTER})
    }}
"""

ENTITIES = f"""
    SELECT (COUNT(DISTINCT ?s) AS ?count)
    WHERE {{
        ?s a ?class .
        FILTER({_DATA_SUBJECT_FILTER})
        FILTER({_SFT_CLASS_FILTER})
    }}
"""

CLASSES = f"""
    SELECT (COUNT(DISTINCT ?class) AS ?count)
    WHERE {{
        ?s a ?class .
        FILTER({_DATA_SUBJECT_FILTER})
        FILTER({_SFT_CLASS_FILTER})
    }}
"""

PROPERTIES = f"""
    SELECT (COUNT(DISTINCT ?property) AS ?count)
    WHERE {{
        ?s ?property ?o .
        FILTER({_DATA_SUBJECT_FILTER})
        FILTER({_SFT_PROPERTY_FILTER})
    }}
"""


# Class discovery is limited to KG-SFT classes used by KG-SFT instances.
LIST_CLASSES = f"""
    SELECT DISTINCT ?class
    WHERE {{
        ?s a ?class .
        FILTER({_DATA_SUBJECT_FILTER})
        FILTER({_SFT_CLASS_FILTER})
    }}
    ORDER BY ?class
"""


LIST_PROPERTIES = f"""
    SELECT DISTINCT ?property
    WHERE {{
        ?s ?property ?o .
        FILTER({_DATA_SUBJECT_FILTER})
        FILTER({_SFT_PROPERTY_FILTER})
    }}
    ORDER BY ?property
"""


# Per-class entity statistics and samples.
ENTITIES_PER_CLASS = """
    SELECT (COUNT(DISTINCT ?s) AS ?count)
    WHERE {
        ?s a %s .
        FILTER(STRSTARTS(STR(?s), "%s"))
    }
"""

SAMPLE_RESOURCE = """
    SELECT ?s
    WHERE {
        ?s a %s .
        FILTER(STRSTARTS(STR(?s), "%s"))
    }
    ORDER BY ?s
    LIMIT 1
"""


# Only KG-SFT predicates used by instances of the given KG-SFT class.
PROPERTIES_OF_CLASS = """
    SELECT DISTINCT ?property
    WHERE {
        ?s a %s ;
           ?property ?o .
        FILTER(STRSTARTS(STR(?s), "%s"))
        FILTER(STRSTARTS(STR(?property), "%s"))
    }
    ORDER BY ?property
"""


# Empirical ranges are measured only on the property values of the class.
PROPERTY_DATATYPES = """
    SELECT DISTINCT (DATATYPE(?o) AS ?dt)
    WHERE {
        ?s a %s ;
           %s ?o .
        FILTER(STRSTARTS(STR(?s), "%s"))
        FILTER(isLiteral(?o))
    }
    ORDER BY ?dt
"""

PROPERTY_RANGE_CLASSES = f"""
    SELECT DISTINCT ?class
    WHERE {{
        ?s a %s ;
           %s ?o .
        ?o a ?class .
        FILTER(STRSTARTS(STR(?s), "{INSTANCE_NAMESPACE}"))
        FILTER(isIRI(?o))
        FILTER({_SFT_CLASS_FILTER})
    }}
    ORDER BY ?class
"""

PROPERTY_HAS_IRI_OBJECT = """
    ASK {
        ?s a %s ;
           %s ?o .
        FILTER(STRSTARTS(STR(?s), "%s"))
        FILTER(isIRI(?o))
    }
"""
