import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from src.schemas import ProposalScope  # noqa: F401  (shared contract)
from src.rag_engine import index_documents, retrieve, reset_index
from src.llm_service import extract_scope, generate_proposal_markdown, LLMError
from src.pdf_exporter import markdown_to_pdf_bytes

load_dotenv()
st.set_page_config(page_title="ScopeFlow AI", layout="wide")

COLUMNS = ["task_name", "category", "assigned_role", "estimated_hours", "hourly_rate", "rationale"]

SAMPLE_NOTES = """Client: Bright Path Dental Clinics. Call notes, messy. They have an old site on a legacy builder, and it's slow on phones. They want a full website revamp, around 10 pages: home, about, 4 treatment pages, team, blog, contact, and a booking page. They want SEO set up properly so they don't lose rankings, they mentioned they have around 90 old URLs. They also want an AI chatbot on the site that answers questions about treatments and prices and captures leads into their CRM. Their brand logo is only a low-res JPEG. Hosting is with a provider the owner says he will check. Timeline: they hope to launch in about 2 months."""


def load_sample() -> None:
    """Fill the text area with the sample client notes."""
    st.session_state["client_input"] = SAMPLE_NOTES


@st.cache_resource(show_spinner="Preparing agency knowledge base...")
def load_knowledge_base() -> int:
    """Index the data files once per app session."""
    return index_documents()


def read_pdf(uploaded_file) -> str:
    """Extract text from every page of an uploaded PDF."""
    reader = PdfReader(uploaded_file)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


def get_source_text(pdf_file) -> str:
    """Use the uploaded PDF if there is one, otherwise the pasted notes."""
    if pdf_file is not None:
        return read_pdf(pdf_file)
    return st.session_state["client_input"].strip()


# Session state keeps results alive between button clicks.
for key, default in {"client_input": "", "scope": None, "proposal_md": None, "final": None}.items():
    st.session_state.setdefault(key, default)

# Sidebar: API key and knowledge base controls
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "OpenAI API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
    )
    st.caption(f"Model: {os.getenv('OPENAI_MODEL', 'gpt-4o-mini')}")
    if st.button("Rebuild knowledge base"):
        reset_index()
        load_knowledge_base.clear()
        st.success(f"Rebuilt with {load_knowledge_base()} chunks.")

st.title("ScopeFlow AI")
st.caption("Turn client notes into a grounded project scope and a client-ready proposal.")

try:
    st.sidebar.caption(f"Knowledge base: {load_knowledge_base()} chunks")
except Exception as error:
    st.error(f"Could not load the knowledge base: {error}")
    st.stop()

# Stage 1: input
st.subheader("1. Client input")
text_tab, pdf_tab = st.tabs(["Paste notes", "Upload RFP (PDF)"])
with text_tab:
    st.text_area("Discovery notes or client email", key="client_input", height=280)
    st.button("Load sample client notes", on_click=load_sample)
with pdf_tab:
    pdf_file = st.file_uploader("Upload an RFP PDF", type=["pdf"])

# Stage 2: analyze
if st.button("Analyze & Generate Scope", type="primary"):
    try:
        source_text = get_source_text(pdf_file)
    except Exception as error:
        st.error(f"Could not read the PDF: {error}")
        source_text = ""

    if not source_text:
        st.error("No text found. Paste client notes, load the sample, or upload a PDF with selectable text.")
    elif not api_key:
        st.error("Add your OpenAI API key in the sidebar or in your .env file.")
    else:
        try:
            with st.spinner("Searching agency context and drafting the scope..."):
                chunks = retrieve(source_text, k=3)
                scope = extract_scope(source_text, chunks, api_key)
            st.session_state["scope"] = scope.model_dump()
            st.session_state["proposal_md"] = None
            st.session_state["final"] = None
            st.success("Scope generated. Review and adjust below.")
        except LLMError as error:
            st.error(str(error))

# Stage 3: review
scope = st.session_state["scope"]
if scope:
    st.divider()
    st.subheader("2. Review and adjust")
    st.markdown(f"**Client:** {scope['client_name']}")
    st.write(scope["project_summary"])

    df = pd.DataFrame(scope["deliverables"], columns=COLUMNS)
    edited = st.data_editor(
        df,
        num_rows="dynamic",
        key="deliverables_editor",
        column_config={
            "estimated_hours": st.column_config.NumberColumn("Est. hours", min_value=0, step=0.5, format="%.1f"),
            "hourly_rate": st.column_config.NumberColumn("Rate ($/hr)", min_value=0, step=5, format="$%d"),
            "rationale": st.column_config.TextColumn("Rationale", width="large"),
        },
    )

    # Recalculate totals from the edited table on every rerun
    edited = edited.fillna(
        {"task_name": "", "category": "", "assigned_role": "", "rationale": "",
         "estimated_hours": 0.0, "hourly_rate": 0.0}
    )
    edited = edited.astype({"estimated_hours": float, "hourly_rate": float})
    total_hours = float(edited["estimated_hours"].sum())
    total_cost = float((edited["estimated_hours"] * edited["hourly_rate"]).sum())

    timeline = st.number_input(
        "Timeline (weeks)", min_value=1, value=max(1, int(scope["timeline_weeks"])), step=1
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Cost", f"${total_cost:,.0f}")
    m2.metric("Total Hours", f"{total_hours:,.1f}")
    m3.metric("Timeline", f"{int(timeline)} weeks")

    left, right = st.columns(2)
    with left:
        st.subheader("Scope creep risks")
        for risk in scope["scope_creep_risks"]:
            st.warning(risk)
    with right:
        st.subheader("Clarifying questions for client")
        for question in scope["clarifying_questions_for_client"]:
            st.info(question)

    with st.expander("Assumptions"):
        for assumption in scope["assumptions"]:
            st.markdown(f"- {assumption}")

    # Stage 4: approve and export
    if st.button("Approve & Generate Final Proposal", type="primary"):
        rows = edited.to_dict("records")
        final_scope = {**scope, "deliverables": rows, "timeline_weeks": int(timeline)}
        try:
            with st.spinner("Drafting the client-facing proposal..."):
                markdown = generate_proposal_markdown(final_scope, total_cost, total_hours, api_key)
            st.session_state["proposal_md"] = markdown
            st.session_state["final"] = {
                "scope": final_scope,
                "total_cost": total_cost,
                "total_hours": total_hours,
            }
        except LLMError as error:
            st.error(str(error))

if st.session_state["proposal_md"]:
    md = st.session_state["proposal_md"]
    final = st.session_state["final"]

    st.divider()
    st.subheader("3. Final proposal")
    st.markdown(md)

    d1, d2 = st.columns(2)
    d1.download_button("Download Markdown", md, file_name="proposal.md", mime="text/markdown")
    d2.download_button(
        "Download PDF",
        markdown_to_pdf_bytes(md),
        file_name="proposal.pdf",
        mime="application/pdf",
    )

    payload = {
        "client_name": final["scope"]["client_name"],
        "total_hours": round(final["total_hours"], 2),
        "total_cost": round(final["total_cost"], 2),
        "timeline_weeks": final["scope"]["timeline_weeks"],
        "deliverables": final["scope"]["deliverables"],
    }
    with st.expander("Simulated CRM webhook payload"):
        st.json(payload)