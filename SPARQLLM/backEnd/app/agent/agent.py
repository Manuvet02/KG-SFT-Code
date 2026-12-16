import re
import sys
import os
import logging
import rdflib

# Configura i path di importazione
agent_dir = os.path.dirname(os.path.abspath(__file__))
app_dir = os.path.dirname(agent_dir)
backend_dir = os.path.dirname(app_dir)

for p in [agent_dir, app_dir, backend_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)


try:
    from .loaders import get_schema_context, load_void_schema
    from .retriever import ExampleRetriever
    from .llm import get_llm
    from .itelos_context import build_itelos_context
except ImportError:
    from loaders import get_schema_context, load_void_schema
    from retriever import ExampleRetriever
    from llm import get_llm
    from itelos_context import build_itelos_context

from config import EXAMPLES_PATH, VOID_PATH
from client import GraphDBClient
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

#Estrae la query SPARQL pulita rimuovendo eventuali blocchi markdown sparql
def extract_sparql_query(text: str) -> str:
    match = re.search(r"```(?:sparql)?(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()

#Valida sintatticamente una query SPARQL in locale usando rdflib
def validate_sparql_syntax(query: str) -> tuple[bool, str | None]:
    try:
        rdflib.plugins.sparql.parser.parseQuery(query)
        return True, None
    except Exception as e:
        return False, str(e)

class SparqLLMAgent:
    def __init__(self, endpoint_url: str = None):
        self.retriever = ExampleRetriever()
        self.llm = get_llm(temperature=0.0)
        self.db_client = GraphDBClient()
        self.schema_context = get_schema_context()
        self.void_schema = load_void_schema()

    #Genera una query SPARQL per la domanda, con loop di validazione e correzione
    def generate_query(self, user_question: str, max_retries: int = 10) -> str:

        #Recupero esempi few-shot
        relevant_examples = self.retriever.retrieve(user_question, k=3)
        few_shot_str = ""
        eligible_examples = [
            ex for ex in relevant_examples
            if ex.get("query") and ex.get("include_in_few_shot", True)
        ]
        for i, ex in enumerate(eligible_examples, 1):
            few_shot_str += f"Esempio {i}:\nDomanda: {ex['question']}\nQuery:\n```sparql\n{ex['query']}\n```\n\n"

        # Contesto iTelos
        itelos_context = build_itelos_context(user_question, relevant_examples, self.void_schema)
        # 2. Prepara il prompt di generazione
        system_prompt = (
            "Sei un assistente specializzato nella scrittura di query SPARQL per il Knowledge Graph "
            "KG-SFT (impianti sportivi e trasporti in Trentino).\n"
            "Usa SOLO classi e proprietà presenti nello schema fornito, senza inventarne. "
            "Se la domanda non è rispondibile con lo schema, restituisci una query vuota commentata "
            "spiegando in un commento cosa manca.\n\n"

            "Applica i passaggi iTelos usando il contesto fornito, senza aggiungere altre richieste al modello:\n"
            "1. Purpose Definition: ricava intento, concetti, attributi e relazioni dalle CQ recuperate.\n"
            "2. Language Definition: collega i termini dell'utente ai termini candidati della teleontologia.\n"
            "3. Knowledge Definition: usa domain e range per stabilire le informazioni necessarie.\n"
            "4. Entity Definition: mappa solo su classi e proprietà presenti nello schema VoID.\n"
            "Usa i risultati precomputati nelle sezioni Markdown iTelos come contesto per la query.\n"
            "La voce 'CQ di riferimento per lo scope' e il suo profilo d'intento delimitano le classi e proprietà pertinenti. "
            "Le altre CQ recuperate sono solo riferimenti secondari: non combinarne i pattern o le proprietà se non servono alla richiesta.\n"
            "Genera pattern solo con classi e proprietà elencate in 'Mapping VoID ammessi'; "
            "non usare proprietà VoID che non compaiono in quella lista.\n"
            "Rispetta answerability, queryStatus, limitation e supportedReformulation indicati per le CQ. "
            "Una CQ parziale o non supportata non giustifica una risposta più forte: non sostituire "
            "silenziosamente la richiesta con una riformulazione. Se manca un mapping o un collegamento "
            "necessario per l'intento originale, restituisci una query vuota commentata.\n"
            "Se un elemento essenziale non è mappabile, restituisci una query vuota commentata. "
            "Non mostrare l'analisi: l'output deve contenere solo la query SPARQL.\n\n"

            "PREFISSI E CLASSI:\n"
            "- Dichiara sempre PREFIX sft: <http://www.semanticweb.org/KG-SFT#>\n"
            "- Nei triple pattern usa i nomi delle classi come nello schema, in minuscolo con underscore "
            "(es. ?x a sft:sport_facility, sft:mean_of_transport).\n\n"

            "URI DELLE ISTANZE:\n"
            "1. Le istanze seguono il pattern http://localhost:8080/source/<Classe>/<id>, dove <Classe> è in CamelCase "
            "(es. .../SportFacility/12, .../MeanOfTransport/3, .../Sport/tennis).\n"
            "2. Molte entità (Sport, Association, Service, Stop, Route, ...) NON hanno rdfs:label: "
            "l'identificativo è nell'URI. NON usare rdfs:label su di esse.\n"
            "3. Per filtrare un'entità specifica usa l'URI completo se noto, altrimenti "
            "FILTER(STRENDS(LCASE(STR(?x)), '/tennis')).\n"
            "4. Nel SELECT restituisci l'ID pulito con "
            "(REPLACE(STR(?x), 'http://localhost:8080/source/<Classe>/', '') AS ?x_id). "
            "L'alias dopo AS deve avere SEMPRE un nome diverso da qualsiasi variabile usata nel WHERE: "
            "scrivi AS ?stop_id, ?route_id, ?facility_id, MAI AS ?stop o AS ?route se ?stop e ?route "
            "compaiono nel WHERE (darebbe MALFORMED QUERY).\n\n"

            "VALORI LETTERALI:\n"
            "5. I valori nel grafo sono in italiano (es. 'calcio', 'pallavolo'): traduci i termini dell'utente.\n"
            "6. Città: usa la proprietà has_city con FILTER(CONTAINS(LCASE(STR(?city)), \"<città>\")).\n"
            "7. Nome di una sport_facility: usa has_name con FILTER(CONTAINS(LCASE(STR(?name)), \"<nome>\")), "
            "perché i nomi possono avere un tag di lingua.\n\n"

            "Usa SELECT DISTINCT quando possibile. "
            "Rispondi esclusivamente con la query in un blocco ```sparql ... ```, senza spiegazioni."
        )

        user_prompt_template = (
            "### Schema\n{schema_context}\n\n"
            "### Esempi di riferimento\n{few_shot_examples}\n\n"
            "### Contesto iTelos\n{itelos_context}\n\n"
            "### Domanda dell'utente\n{user_question}\n\n"
            "Genera la query SPARQL corrispondente:"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", user_prompt_template)
        ])

        chain = prompt | self.llm
        
        # Chiamata
        response = chain.invoke({
            "schema_context": self.schema_context,
            "few_shot_examples": few_shot_str,
            "itelos_context": itelos_context,
            "user_question": user_question
        })
        
        raw_output = response.content
        sparql_query = extract_sparql_query(raw_output)

        #Validazione e Correzione
        retries = 0
        is_valid, error_msg = validate_sparql_syntax(sparql_query)
        
        while not is_valid and retries < max_retries:
            logger.warning(f"Sintassi SPARQL non valida (tentativo {retries+1}/{max_retries}): {error_msg}")
            
            correction_system = (
                "Sei un parser e correttore di query SPARQL. Identifica l'errore di sintassi e correggilo.\n"
                "Rispondi esclusivamente con la query SPARQL corretta racchiusa in un blocco di codice markdown ```sparql ... ```."
            )
            
            correction_user = (
                "La query SPARQL generata contiene un errore di sintassi.\n\n"
                "Query errata:\n"
                "```sparql\n{bad_query}\n```\n\n"
                "Errore riscontrato:\n{error_msg}\n\n"
                "Riscrivi la query SPARQL corretta:"
            )
            
            correction_prompt = ChatPromptTemplate.from_messages([
                ("system", correction_system),
                ("user", correction_user)
            ])
            
            correction_chain = correction_prompt | self.llm
            correction_response = correction_chain.invoke({
                "bad_query": sparql_query,
                "error_msg": error_msg
            })
            
            sparql_query = extract_sparql_query(correction_response.content)
            is_valid, error_msg = validate_sparql_syntax(sparql_query)
            retries += 1

        if not is_valid:
            logger.error(f"Impossibile generare una query SPARQL valida dopo {max_retries} tentativi.")
        
        # Ritorna comunque la query per ispezione
        return sparql_query

    #Esegue la query SPARQL generata su GraphDB (se online) e riassume il risultato
    def execute_and_summarize(self, user_question: str, sparql_query: str) -> dict:
        result_dict = {
            "question": user_question,
            "query": sparql_query,
            "raw_results": None,
            "summary": None,
            "status": "success"
        }

        # Tenta l'esecuzione su GraphDB
        try:
            raw_results = self.db_client.execute_query(sparql_query)
            result_dict["raw_results"] = raw_results
        except Exception as e:
            # Se GraphDB è offline o la query fallisce
            logger.error(f"Errore durante l'esecuzione della query su GraphDB: {e}")
            result_dict["status"] = "error"
            result_dict["error_message"] = str(e)
            result_dict["summary"] = (
                "Impossibile eseguire la query. Verifica che l'istanza GraphDB sia avviata e che "
                "il repository sia configurato correttamente."
            )
            return result_dict

        # Se l'esecuzione ha successo, riassume i risultati
        try:
            # Estrae i binding per renderli più leggibili nel prompt di sintesi
            bindings = raw_results.get("results", {}).get("bindings", [])
            if not bindings:
                result_dict["summary"] = "Non ho trovato risultati nel Knowledge Graph per questa domanda."
                return result_dict

            # Formatta i dati grezzi per l'LLM
            formatted_data = []
            for b in bindings:
                row = {k: v["value"] for k, v in b.items()}
                formatted_data.append(row)

            # Genera il riassunto
            summary_system = "Sei un assistente amichevole che presenta i risultati di un Knowledge Graph in modo chiaro e leggibile in italiano."
            summary_user = (
                "Domanda dell'utente: {question}\n\n"
                "Risultati restituiti dal Knowledge Graph:\n{data}\n\n"
                "Formula una risposta in linguaggio naturale chiara, coincisa e accurata basandoti solo sui dati sopra:"
            )
            
            summary_prompt = ChatPromptTemplate.from_messages([
                ("system", summary_system),
                ("user", summary_user)
            ])
            
            summary_chain = summary_prompt | self.llm
            summary_response = summary_chain.invoke({
                "question": user_question,
                "data": str(formatted_data)
            })
            result_dict["summary"] = summary_response.content
        except Exception as e:
            logger.error(f"Errore durante la sintesi dei risultati: {e}")
            result_dict["summary"] = f"Query eseguita con successo. Trovati {len(bindings)} risultati."

        return result_dict

    #Esegue l'intero flusso: generazione -> esecuzione -> sintesi
    def ask(self, user_question: str) -> dict:
        query = self.generate_query(user_question)
        return self.execute_and_summarize(user_question, query)
