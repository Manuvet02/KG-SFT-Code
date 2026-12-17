import re
import unicodedata

from rank_bm25 import BM25Okapi

try:
    from .loaders import load_examples
except ImportError:
    from loaders import load_examples


STOPWORDS = {
    "a", "ad", "al", "alla", "alle", "anche", "che", "chi", "ci", "con",
    "da", "dal", "dalla", "dalle", "dei", "del", "della", "delle", "di",
    "e", "ed", "gli", "il", "in", "la", "le", "lo", "ma", "nei", "nel",
    "nella", "nelle", "non", "o", "per", "se", "su", "tra", "un", "una",
    "uno", "i", "the", "a", "an", "and", "are", "at", "by", "for", "from",
    "how", "is", "of", "on", "or", "the", "to", "what", "which", "who", "with",
    "does", "do", "can", "currently", "specific", "each", "any", "there",
    "facility", "facilities", "venue", "venues", "sport", "sports", "sportivo",
    "sportivi", "sportiva", "sportive", "impianto", "impianti", "has", "sft", "pipeline", "intent",
    "action", "target", "relation", "relations", "attribute", "attributes", "filter",
    "filters", "answer", "shape", "response", "required", "none", "supported",
}

# Lightweight Italian/English expansion for frequent KG-SFT phrasings.
SYNONYMS = {
    "dove": {"location", "located", "city", "address"},
    "localizzazione": {"location", "located", "city", "address"},
    "posizione": {"location", "located", "city", "address"},
    "ubicato": {"location", "located", "city", "address"},
    "ubicata": {"location", "located", "city", "address"},
    "citta": {"city", "town", "urban", "area"},
    "comune": {"city", "town", "urban", "area"},
    "indirizzo": {"address", "location"},
    "capienza": {"capacity", "seats"},
    "capacita": {"capacity", "seats"},
    "posti": {"capacity", "seats"},
    "aperto": {"open", "status"},
    "aperta": {"open", "status"},
    "chiuso": {"closed", "status"},
    "chiusa": {"closed", "status"},
    "stato": {"status", "open", "closed"},
    "prenotazione": {"reservation", "service"},
    "prenotazioni": {"reservation", "service"},
    "prenotare": {"reservation", "reserve", "service"},
    "accessibile": {"accessible", "accessibility", "disability"},
    "accessibilita": {"accessible", "accessibility"},
    "disabilita": {"disability", "accessibility"},
    "servizi": {"services", "service", "offer"},
    "servizio": {"service", "services"},
    "mezzo": {"transport", "mean", "public"},
    "mezzi": {"transport", "means", "public"},
    "trasporto": {"transport", "public"},
    "trasporti": {"transport", "public"},
    "autobus": {"bus", "transport"},
    "treno": {"train", "transport"},
    "fermata": {"stop", "transport"},
    "fermate": {"stops", "stop", "transport"},
    "vicino": {"near", "proximity", "closest"},
    "vicina": {"near", "proximity", "closest"},
    "vicini": {"near", "proximity", "closest"},
    "piu": {"most", "closest", "average"},
    "tempo": {"time", "travel"},
    "durata": {"time", "travel", "duration"},
    "viaggio": {"travel", "route", "time"},
    "medio": {"average", "mean"},
    "media": {"average", "mean"},
    "ciclabile": {"bike", "bike-line", "path"},
    "bicicletta": {"bike", "bike-line", "path"},
    "bici": {"bike", "bike-line", "path"},
    "pista": {"path", "bike-line"},
    "sci": {"ski", "skiing"},
    "sciistica": {"ski", "skiing"},
    "orario": {"timetable", "opening", "closing", "hours"},
    "orari": {"timetable", "opening", "closing", "hours"},
    "apertura": {"opening", "hours", "timetable"},
    "chiusura": {"closing", "hours", "timetable"},
    "trova": {"find", "list", "which"},
    "trovare": {"find", "list", "which"},
    "mostra": {"show", "list", "which"},
    "mostrare": {"show", "list", "which"},
    "elenca": {"list", "which"},
    "elencare": {"list", "which"},
}


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokenize(text: str, expand_synonyms: bool = False) -> list[str]:
    normalized = re.sub(r"([a-z])([A-Z])", r"\1 \2", _normalize(text))
    raw_tokens = re.findall(r"[a-z0-9]+", normalized)
    result = []
    for token in raw_tokens:
        token = token.strip()
        if token and token not in STOPWORDS:
            result.append(token)
        if expand_synonyms:
            result.extend(sorted(SYNONYMS.get(token, set())))
    return result


class ExampleRetriever:
    def __init__(self, examples: list[dict] = None):
        if examples is None:
            examples = load_examples()
        self.examples = sorted(examples, key=lambda ex: (ex.get("id", ""), ex.get("question", "")))
        self.corpus = [
            tokenize(" ".join((
                ex.get("question", ""),
                ex.get("keywords", ""),
                ex.get("intent_profile", ""),
            )))
            for ex in self.examples
        ]
        self.document_tokens = [set(tokens) for tokens in self.corpus]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus and any(self.corpus) else None

    def scores(self, query: str) -> list[dict]:
        #Return ranked matches with BM25 score and the shared normalized terms
        query_tokens = tokenize(query, expand_synonyms=True)
        if self.bm25 is None or not query_tokens:
            return []

        raw_scores = self.bm25.get_scores(query_tokens)
        ranked = []
        query_terms = set(query_tokens)
        document_frequency = {
            term: sum(term in document for document in self.document_tokens)
            for term in query_terms
        }
        for index, raw_score in enumerate(raw_scores):
            matched_terms = sorted(query_terms.intersection(self.document_tokens[index]))
            # Do not fill the top-K with unrelated entries when BM25 has no lexical evidence.
            if not matched_terms:
                continue
            result = dict(self.examples[index])
            result["retrieval_score"] = float(raw_score)
            result["retrieval_matches"] = matched_terms
            result["retrieval_specific_matches"] = [
                term for term in matched_terms
                if document_frequency[term] <= max(2, len(self.document_tokens) // 2)
            ]
            ranked.append(result)

        return sorted(
            ranked,
            key=lambda result: (
                -result["retrieval_score"],
                -len(result["retrieval_matches"]),
                result.get("id", ""),
                result.get("question", ""),
            ),
        )

    def retrieve(self, query: str, k: int = 3, min_score: float | None = None) -> list[dict]:
        if k <= 0:
            return []
        ranked = self.scores(query)
        if min_score is not None:
            ranked = [result for result in ranked if result["retrieval_score"] >= min_score]
        return ranked[:k]
