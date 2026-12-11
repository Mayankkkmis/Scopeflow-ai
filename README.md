# ScopeFlow AI

An AI-powered proposal and project scoping tool for digital agencies. Paste client discovery notes or upload an RFP PDF, and the app retrieves relevant agency rates, past projects, and SOPs, then generates a structured scope with hour estimates, risks, and clarifying questions. Account managers can edit the scope, then export a client-ready proposal as Markdown or PDF.

## Tech Stack
Python 3.10+, Streamlit, OpenAI API, Pydantic, ChromaDB, pypdf, fpdf2, pandas.

## Setup

1. Clone the repository and open the folder.
2. Create and activate a virtual environment:
python -m venv venv
venv\Scripts\Activate.ps1 # Windows PowerShell
source venv/bin/activate # Mac/Linux
3. Install the packages:
pip install -r requirements.txt
4. Create a `.env` file in the project root with your key:
4. Create a `.env` file in the project root with your key:

OPENAI_API_KEY=your-key-here
OPENAI_MODEL=gpt-4o-mini


## Run the App

streamlit run app.py

Use the sidebar to confirm your API key. The first run builds the knowledge base in `chroma_db/` from the files in `data/`, and it downloads a small embedding model, so it needs internet once.

## Project Structure

- `data/`: synthetic agency rate card, past projects, and SOPs used for retrieval
- `src/schemas.py`: Pydantic models that define the structured scope
- `src/rag_engine.py`: indexes the data files and retrieves relevant context
- `src/llm_service.py`: calls the LLM and writes the client proposal
- `src/pdf_exporter.py`: converts the Markdown proposal to PDF
- `app.py`: the Streamlit interface with four stages: input, analyze, review, export

## Workflow

1. Input: paste notes, upload a PDF, or load the sample client.
2. Analyze: retrieve context and generate the scope.
3. Review: edit hours and rates, and check risks and questions.
4. Export: approve, then download the proposal.

## Notes

- API keys are read from `.env` and are never committed.
- To rebuild the knowledge base after editing the data files, use the sidebar's "Rebuild knowledge base" button.