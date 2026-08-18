import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s %(message)s")

from app.startup import build_app_state
from app.rag_chain import RAGService
from app.session_manager import SessionManager

state = build_app_state(max_contracts=None)

rag = RAGService(
    knowledge_base=state.knowledge_base,
    session_manager=state.session_manager,
    settings=state.settings,
    contract_full_text=state.contract_full_text,
)

response = rag.chat(
    session_id="manual-test-1",
    question='Highlight the parts (if any) of this contract related to "Governing Law" that should be reviewed by a lawyer. Details: Which state/country\'s law governs the interpretation of the contract?',
    contract_title="KIROMICBIOPHARMA,INC_05_11_2020-EX-10.23-CONSULTING AGREEMENT",
)

print("ANSWER:", response.answer)
if response.source_documents:
    print("SOURCE:", response.source_documents[0]["metadata"].get("source"))
    print("CONTEXT:", response.source_documents[0]["content"])
else:
    print("SOURCE: (no source documents returned)")