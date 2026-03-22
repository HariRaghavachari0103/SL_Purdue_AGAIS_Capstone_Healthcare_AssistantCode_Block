# Agentic Healthcare Assistant Implementation Plan

## Goal Description
The objective is to build a complex, multi-tool **Agentic Healthcare Assistant** using **LangGraph**. The assistant will act as a virtual medical coordinator capable of breaking down complex, multi-step user queries (e.g., *"Summarize my dad's history and book an appointment"*) and sequentially utilizing distinct analytical tools to fully complete the workflow autonomously.

## Architecture & Framework (LangGraph ReAct)
We will implement a **Tool-Calling ReAct Graph** utilizing `ChatGroq` (`llama-3.3-70b-versatile`) as the central cognitive engine. 

1. **State & Memory Definition**: We will overlay LangGraph's `MemorySaver` checkpointer so the agent mathematically maintains persistent medical context over long conversational sessions.
2. **The Toolkit (APIs & Functions)**:
   - `Medical_RAG_Tool`: A local FAISS semantic vector store retriever loaded with the provided `sample_report_*.pdf` documents to reliably answer questions about patient history.
   - `Appointment_Manager_Tool`: A custom Python tool that interfaces seamlessly with [records.xlsx](file:///Users/hari_raghavachari/AI%20Simplilearn,%20Purdue%20AGAIS%20Documents/Module%2008%20-%20Capstone%20Project/InsightForge/records.xlsx) (converted internally to a dynamic data structure) to intelligently check doctor availability and lock in booking slots.
   - `Web_Search_Tool`: Integration of the `DuckDuckGoSearchRun` LangChain tool to pull real-time, external Internet medical definitions and disease treatments.
3. **Agent Flow**: A cohesive ReAct loop. The LLM examines user input, decides which initial tool to call, analyzes the output, decides if it needs a *second* tool context, analyzes that, and loops until the entire multi-step request is complete before replying to the user.

## Directory Structure
```text
/Healthcare Assistant/
├── src/
│   ├── database.py       # Interacts with records.xlsx for booking slots
│   ├── vector_store.py   # Processes the PDFs into localized FAISS memory
│   ├── tools.py          # Binds Web Search, DB, and FAISS into callable Tools
│   ├── agent.py          # Orchestrates the overarching ReAct Tool-Calling graph
│   ├── evaluator.py      # Automated MLOps validation suite
├── app.py                # Streamlit Dashboard (Views, Traces, Diagnostics)
├── data/                 # Directory holding localized vectors and state files
```

## Proposed Changes

### Backend & Knowledge Bases
- #### [NEW] [vector_store.py](file:///Users/hari_raghavachari/AI Simplilearn, Purdue AGAIS Documents/Module 08 - Capstone Project/Healthcare Assistant/src/vector_store.py)
  Uses `pypdf` overlaid with HuggingFace embeddings stringing the sample medical reports securely into an un-hallucinatable FAISS index.
- #### [NEW] [database.py](file:///Users/hari_raghavachari/AI Simplilearn, Purdue AGAIS Documents/Module 08 - Capstone Project/Healthcare Assistant/src/database.py)
  Imports the stagnant [records.xlsx](file:///Users/hari_raghavachari/AI%20Simplilearn,%20Purdue%20AGAIS%20Documents/Module%2008%20-%20Capstone%20Project/InsightForge/records.xlsx) into an actionable, dynamic Pandas/SQLite dataset allowing the bot to interactively book slots.
- #### [NEW] [tools.py](file:///Users/hari_raghavachari/AI Simplilearn, Purdue AGAIS Documents/Module 08 - Capstone Project/Healthcare Assistant/src/tools.py)
  Explicitly formalizes the `@tool` configurations allowing the LangGraph orchestrator to "see" and utilize our backends and the external Web.

### Multi-Agent Orchestration
- #### [NEW] [agent.py](file:///Users/hari_raghavachari/AI Simplilearn, Purdue AGAIS Documents/Module 08 - Capstone Project/Healthcare Assistant/src/agent.py)
  Compiles the `create_react_agent` state powered by Groq, securely bound alongside the custom toolkit array and user-specific memory threading.

### GUI & MLOps Parameters
- #### [NEW] [app.py](file:///Users/hari_raghavachari/AI Simplilearn, Purdue AGAIS Documents/Module 08 - Capstone Project/Healthcare Assistant/app.py)
  An interactive interface containing layered views (Patient vs Doctor dashboard parameters) and real-time planning/trace logs so we can clinically observe the AI's internal thought execution.
- #### [NEW] [evaluator.py](file:///Users/hari_raghavachari/AI Simplilearn, Purdue AGAIS Documents/Module 08 - Capstone Project/Healthcare Assistant/src/evaluator.py)
  Mathematical testing asserting that a multi-hop request explicitly generated the correct permutation of tool activations reliably.

## Verification Plan
1. We will launch [app.py](file:///Users/hari_raghavachari/AI%20Simplilearn,%20Purdue%20AGAIS%20Documents/Module%2008%20-%20Capstone%20Project/Banking%20CX%20Agent/app.py) and submit a complex prompt: *"Summarize David's report, then book an appointment, and look up latest treatments for his condition."*
2. We must visually verify in the interface Log Trace that the Agent iteratively executes the `RAG Tool` -> then assesses -> executes the `Booking Tool` -> then the `Web Tool` effectively in a single cognitive turn.
