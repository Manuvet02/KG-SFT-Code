from rdflib import URIRef

from metadata.models import PropertyInfo
from metadata import queries


class PropertyExtractor:
    """Extract empirical property ranges for instances of one KG-SFT class."""

    def __init__(self, graphdb):
        self.graphdb = graphdb

    @staticmethod
    def _bindings(result):
        return result.get("results", {}).get("bindings", [])

    def list_property_iris(self, class_iri: str) -> list[str]:
        query = queries.PROPERTIES_OF_CLASS % (
            URIRef(class_iri).n3(),
            queries.INSTANCE_NAMESPACE,
            queries.KG_NAMESPACE,
        )
        result = self.graphdb.execute_query(query)
        return [row["property"]["value"] for row in self._bindings(result)]

    def _datatypes(self, class_iri: str, property_iri: str) -> list[str]:
        query = queries.PROPERTY_DATATYPES % (
            URIRef(class_iri).n3(),
            URIRef(property_iri).n3(),
            queries.INSTANCE_NAMESPACE,
        )
        result = self.graphdb.execute_query(query)
        return sorted({row["dt"]["value"] for row in self._bindings(result) if "dt" in row})

    def _range_classes(self, class_iri: str, property_iri: str) -> list[str]:
        query = queries.PROPERTY_RANGE_CLASSES % (
            URIRef(class_iri).n3(),
            URIRef(property_iri).n3(),
        )
        result = self.graphdb.execute_query(query)
        return sorted({row["class"]["value"] for row in self._bindings(result)})

    def _has_iri_objects(self, class_iri: str, property_iri: str) -> bool:
        query = queries.PROPERTY_HAS_IRI_OBJECT % (
            URIRef(class_iri).n3(),
            URIRef(property_iri).n3(),
            queries.INSTANCE_NAMESPACE,
        )
        result = self.graphdb.execute_query(query)
        return bool(result.get("boolean", False))

    def extract_for_class(self, class_iri: str) -> list[PropertyInfo]:
        property_infos = []
        for property_iri in self.list_property_iris(class_iri):
            datatypes = self._datatypes(class_iri, property_iri)
            range_classes = self._range_classes(class_iri, property_iri)
            has_iri_objects = self._has_iri_objects(class_iri, property_iri)
            property_infos.append(PropertyInfo(
                iri=property_iri,
                domain=class_iri,
                range_classes=range_classes,
                datatypes=datatypes,
                is_object_property=has_iri_objects or bool(range_classes),
            ))
        return property_infos
