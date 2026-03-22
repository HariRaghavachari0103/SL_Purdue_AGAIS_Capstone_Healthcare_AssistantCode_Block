# Healthcare Assistant Final Code Blocks

## Streamlit Dashboard - `app.py`

```python
import streamlit as st
import sqlite3
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from src.agent import agent_executor, get_system_prompt
from src.database import DB_PATH

st.set_page_config(page_title="Healthcare Assistant", layout="wide")

# Interactive Sidebar Mapping
with st.sidebar:
    st.markdown("## 🏥 Healthcare Assistant")
    st.caption("Agentic ReAct Framework")
    tab = st.radio("Navigation", ["💬 Virtual Medical Assistant", "📅 Doctor's Calendar", "🗃️ Patient Database"])

if tab == "💬 Virtual Medical Assistant":
    st.title("Patient Support Chat")
    st.markdown("I am your Agentic Coordinator. Ask me to dig up an EHR summary, check doctor schedules, or seamlessly book you an appointment!")
    
    # Initialize Memory Thread tracking
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
        
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    if user_input := st.chat_input("Ex: 'Summarize David's report then book him a Cardiology appointment.'"):
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
            
        with st.spinner("Analyzing multi-hop request and evaluating Tool access..."):
            # Prepare configuration with persistent thread ID for the MemorySaver Checkpointer
            config = {"configurable": {"thread_id": "session_hari_healthcare_1"}}
            
            # Injecting System constraints gracefully on the exact first turn
            messages = []
            if len(st.session_state.chat_history) == 1:
                messages.append(SystemMessage(content=get_system_prompt()))
            messages.append(HumanMessage(content=user_input))
            
            try:
                # Trigger the Cognitive ReAct Engine Loop
                response = agent_executor.invoke({"messages": messages}, config=config)
                
                # Unpack the absolute final conversational response from the Model
                final_answer = response["messages"][-1].content
                
                with st.chat_message("assistant"):
                    st.markdown(final_answer)
                
                st.session_state.chat_history.append({"role": "assistant", "content": final_answer})
            except Exception as e:
                st.error(f"Error executing agent workflow (Please check API Keys): {str(e)}")

elif tab == "📅 Doctor's Calendar":
    st.title("Appointment Scheduling Backend")
    st.write("Live synchronization with the internal SQLite appointment booking system.")
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM appointments ORDER BY appointment_time", conn)
        conn.close()
        st.dataframe(df, use_container_width=True, hide_index=True)
    except Exception:
        st.warning("Database not initialized yet. Please type 'hello' into the chat to load defaults.")

elif tab == "🗃️ Patient Database":
    st.title("EHR Patient Master Sheet")
    st.write("Synchronized mapping displaying internal `records.xlsx` patient profiles.")
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM patients", conn)
        conn.close()
        st.dataframe(df, use_container_width=True, hide_index=True)
    except Exception:
        st.warning("Database not initialized. Please interact with the chat to load defaults.")

```

## ReAct LangGraph Orchestrator - `src/agent.py`

```python
import os
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from src.tools import TOOLKIT
from dotenv import load_dotenv

load_dotenv()

# Initialize the secure cloud-based reasoning model
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Establish conversational memory for persistent multi-turn context
memory = MemorySaver()

# Compile the ReAct LangGraph Architecture
agent_executor = create_react_agent(
    model=llm,
    tools=TOOLKIT,
    checkpointer=memory,
)

def get_system_prompt():
    return """You are an advanced, empathetic Agentic Healthcare Assistant.
Your job is to securely manage patient records, book appointments, summarize clinical histories, and research medical data.

You have access to a suite of highly specific tools:
1. EHR Database Lookup (fetch_ehr)
2. EHR Database Update (update_ehr)
3. Medical PDF RAG Search (search_medical_reports) - Use this to dig through internal documents.
4. Doctor Schedule Checking (check_doctor_schedule)
5. Appointment Booking (schedule_appointment)
6. Live Medical Web Search (search_medical_web) - Use this for diseases or treatments.

CRITICAL INSTRUCTIONS:
- You EXCEL at multi-hop reasoning. If a user asks "Summarize David's report and book him an appointment", you MUST execute multiple tools sequentially in a single turn. (e.g. read PDF -> check schedule -> book slot).
- Always be empathetic, professional, and HIPAA-compliant in your tone.
- When retrieving Web info, explicitly cite: "According to online medical sources... Note: Always consult a physician."
"""

```

## FAISS RAG Generator - `src/vector_store.py`

```python
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_DIR = os.path.join(BASE_DIR, "data", "faiss_index")

def build_vector_store():
    # Only load sample clinical reports
    loader = PyPDFDirectoryLoader(BASE_DIR, glob="sample_report_*.pdf")
    docs = loader.load()
    if not docs:
        print("No sample_reports found.")
        return False
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splits = text_splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    os.makedirs(os.path.dirname(VECTOR_DIR), exist_ok=True)
    vectorstore.save_local(VECTOR_DIR)
    print("Clinical Vector Store Compiled via FAISS.")
    return True

def get_medical_retriever():
    if not os.path.exists(VECTOR_DIR):
        if not build_vector_store():
            return None
            
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(VECTOR_DIR, embeddings, allow_dangerous_deserialization=True)
    return vectorstore.as_retriever(search_kwargs={"k": 3})

```

## SQLite Database Converter - `src/database.py`

```python
import sqlite3
import pandas as pd
import os
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "healthcare.db")
EXCEL_PATH = os.path.join(BASE_DIR, "records.xlsx")

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    
    # Convert rigid Excel patient data to dynamic SQLite tables internally
    if os.path.exists(EXCEL_PATH):
        df_patients = pd.read_excel(EXCEL_PATH)
        df_patients.to_sql("patients", conn, if_exists="replace", index=False)
        
    c = conn.cursor()
    # Mock scheduling API internally mapped
    c.execute('''CREATE TABLE IF NOT EXISTS appointments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_name TEXT,
        doctor_name TEXT,
        appointment_time TEXT,
        status TEXT
    )''')
    
    # Pre-populate dynamic scheduling
    c.execute("SELECT COUNT(*) FROM appointments")
    if c.fetchone()[0] == 0:
        tmrw = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        mock_data = [
            ("None", "Dr. Smith (Cardiology)", f"{tmrw} 10:00 AM", "Available"),
            ("None", "Dr. Smith (Cardiology)", f"{tmrw} 02:00 PM", "Available"),
            ("None", "Dr. Jones (Neurology)", f"{tmrw} 09:00 AM", "Available"),
            ("None", "Dr. Lee (General Medicine)", f"{tmrw} 11:30 AM", "Available"),
            ("None", "Dr. Miller (Nephrology)", f"{tmrw} 01:00 PM", "Available"),
        ]
        c.executemany("INSERT INTO appointments(patient_name, doctor_name, appointment_time, status) VALUES (?, ?, ?, ?)", mock_data)
        
    conn.commit()
    conn.close()

def get_patient_summary(name: str) -> str:
    """Finds specific patient summaries safely from DataFrame."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM patients WHERE Name LIKE ?", conn, params=('%'+name+'%',))
    conn.close()
    if df.empty: return f"Patient {name} not found in structured DB."
    return str(df.to_dict(orient="records")[0])

def update_patient_summary(name: str, additional_notes: str) -> str:
    """Appends newly generated information systematically back to patient profiles."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT Summary FROM patients WHERE Name LIKE ?", ('%'+name+'%',))
    row = c.fetchone()
    if not row:
        conn.close()
        return "Patient not found."
    
    new_summary = f"{row[0]} | UPDATE: {additional_notes}" if pd.notna(row[0]) else additional_notes
    c.execute("UPDATE patients SET Summary = ? WHERE Name LIKE ?", (new_summary, '%'+name+'%'))
    conn.commit()
    
    # Update physical file
    df = pd.read_sql_query("SELECT * FROM patients", conn)
    df.to_excel(EXCEL_PATH, index=False)
    conn.close()
    return f"Successfully updated health records for {name}."

def get_available_appointments(doctor: str = "") -> str:
    conn = sqlite3.connect(DB_PATH)
    query = "SELECT id, doctor_name, appointment_time FROM appointments WHERE status='Available'"
    params = ()
    if doctor:
        query += " AND doctor_name LIKE ?"
        params = ('%'+doctor+'%',)
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    if df.empty: return "No available slots found."
    return df.to_markdown()

def book_appointment(patient_name: str, doctor: str, time: str) -> str:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id FROM appointments WHERE status='Available' AND doctor_name LIKE ? AND appointment_time LIKE ?", ('%'+doctor+'%', '%'+time+'%'))
    row = c.fetchone()
    if not row:
        conn.close()
        return "Slot is unavailable. Please check fresh schedule."
    
    appt_id = row[0]
    c.execute("UPDATE appointments SET patient_name=?, status='Booked' WHERE id=?", (patient_name, appt_id))
    conn.commit()
    conn.close()
    return f"Successfully confirmed appointment for {patient_name} with {doctor} at {time}."

init_db()

```

## LangChain Toolkit Definitions - `src/tools.py`

```python
from langchain_core.tools import tool
from duckduckgo_search import DDGS
from src.database import get_patient_summary, update_patient_summary, get_available_appointments, book_appointment
from src.vector_store import get_medical_retriever

@tool
def fetch_ehr(patient_name: str) -> str:
    """Retrieve structured patient summary and contact info from the EHR database."""
    return get_patient_summary(patient_name)

@tool
def update_ehr(patient_name: str, notes: str) -> str:
    """Update a patient's structured EHR summary with new diagnostic notes or appointments."""
    return update_patient_summary(patient_name, notes)

@tool
def check_doctor_schedule(doctor_specialty: str = "") -> str:
    """Check available appointment slots. Pass an optional specialty like 'Cardiology' to filter."""
    return get_available_appointments(doctor_specialty)

@tool
def schedule_appointment(patient_name: str, doctor_name: str, time: str) -> str:
    """Book a confirmed available slot. Must pass EXACT doctor name and time from check_doctor_schedule."""
    return book_appointment(patient_name, doctor_name, time)

@tool
def search_medical_reports(query: str) -> str:
    """Search unstructured internal medical PDFs to retrieve historical clinical test reports."""
    retriever = get_medical_retriever()
    if not retriever: return "RAG Database offline."
    docs = retriever.invoke(query)
    return "\n\n".join([d.page_content for d in docs])

@tool
def search_medical_web(query: str) -> str:
    """Search the live internet (Medline, WHO, etc.) for up-to-date disease classifications, symptoms, and treatment info."""
    try:
        results = DDGS().text(query, max_results=3)
        return "\n".join([f"Source: {r['title']}\nSnippet: {r['body']}" for r in results])
    except Exception as e:
        return f"Web search failed: {str(e)}"

# Standardized toolkit array exported to LangGraph
TOOLKIT = [
    fetch_ehr, 
    update_ehr, 
    check_doctor_schedule, 
    schedule_appointment, 
    search_medical_reports, 
    search_medical_web
]

```

## MLOps Automated Evaluator - `src/evaluator.py`

```python
import os
import sys

# Connect internal library
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage, SystemMessage
from src.agent import agent_executor, get_system_prompt

def run_evaluation():
    print("="*80)
    print("Healthcare Assistant - Multi-Hop Accuracy Evaluation")
    print("="*80)
    
    # We forcefully test a heavily complex single-turn multi-tool request
    test_query = "Read David's clinical report. Then, check the doctor schedule for Cardiology. Then, autonomously book an appointment for David with Dr. Smith (Cardiology) at 10:00 AM."
    
    print(f"Executing Complex Medical Trace: '{test_query}'\n")
    
    config = {"configurable": {"thread_id": "eval_trace_healthcare_1"}}
    messages = [
        SystemMessage(content=get_system_prompt()),
        HumanMessage(content=test_query)
    ]
    
    try:
        # Loop iteration block
        response = agent_executor.invoke({"messages": messages}, config=config)
        messages_out = response["messages"]
        
        # Analyze the execution trace to verify correct multi-hop sequences mapped to actual Python wrappers
        executed_tools = [msg.name for msg in messages_out if msg.type == "tool"]
        
        print(f"Total Tools Executed Autonomously in sequence: {len(executed_tools)}")
        print(f"Execution Path Trace:\n START -> {' -> '.join(executed_tools)} -> END")
        
        if "search_medical_reports" in executed_tools and "check_doctor_schedule" in executed_tools and "schedule_appointment" in executed_tools:
            print("\n[PASS] Agent successfully reasoned and completed a 3-hop automated workflow loop!")
        else:
            print("\n[FAIL] Agent stopped prematurely before fulfilling all directives organically.")
            
        print(f"\nFinal Synthetic Output Sent To User:\n{messages_out[-1].content}")
        
    except Exception as e:
        print(f" [ERROR] MLOps Trace failed: {str(e)}")

        
    print("\n" + "="*80)

if __name__ == "__main__":
    run_evaluation()

```

