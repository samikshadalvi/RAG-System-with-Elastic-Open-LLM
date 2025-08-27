# ui/streamlit_app.py
# Streamlit UI for the RAG system

import streamlit as st
import requests
import json
from typing import Dict, List
import time

# Configuration
API_BASE_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="RAG System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stAlert {
        margin-top: 1rem;
    }
    .citation-box {
        background-color: #f0f2f6;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .answer-box {
        background-color: #1e3a4c;
        border-radius: 10px;
        padding: 15px;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("📚 RAG System - Document Q&A")
st.markdown("Ask questions about your documents using Retrieval-Augmented Generation")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Retrieval mode selection
    retrieval_mode = st.selectbox(
        "Retrieval Mode",
        ["hybrid", "elser_only"],
        index=0,
        help="Choose between hybrid search (ELSER + Dense + BM25) or ELSER-only"
    )
    
    # Top-k selection
    top_k = st.slider(
        "Number of Documents to Retrieve",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of relevant documents to retrieve for answering"
    )
    
    st.divider()
    
    # Document ingestion section
    st.header("📁 Document Management")
    
    # Google Drive folder ID input
    folder_id = st.text_input(
        "Google Drive Folder ID",
        placeholder="Enter your Google Drive folder ID",
        help="The ID of the Google Drive folder containing PDFs"
    )
    
    # Ingest documents button
    if st.button("🔄 Ingest Documents", type="primary", use_container_width=True):
        with st.spinner("Ingesting documents..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/ingest",
                    json={"folder_id": folder_id} if folder_id else {}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    st.success(
                        f"✅ Successfully ingested {result['documents_processed']} documents "
                        f"creating {result['chunks_created']} chunks"
                    )
                else:
                    st.error(f"❌ Error: {response.json().get('detail', 'Unknown error')}")
            
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to API. Please ensure the FastAPI server is running.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    st.divider()
    
    # System status
    st.header("📊 System Status")
    
    if st.button("🔍 Check Status", use_container_width=True):
        try:
            response = requests.get(f"{API_BASE_URL}/healthz")
            if response.status_code == 200:
                status = response.json()
                
                if status['status'] == 'healthy':
                    st.success("✅ System is healthy")
                else:
                    st.warning("⚠️ System issues detected")
                
                st.json(status)
            else:
                st.error("❌ Failed to check status")
        
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("💬 Ask a Question")
    
    # Question input
    question = st.text_area(
        "Enter your question:",
        placeholder="What would you like to know about the documents?",
        height=100
    )
    
    # Submit button
    if st.button("🚀 Get Answer", type="primary", use_container_width=True):
        if question:
            # Show progress
            with st.spinner("🔍 Searching documents and generating answer..."):
                try:
                    # Make API request
                    response = requests.post(
                        f"{API_BASE_URL}/query",
                        json={
                            "question": question,
                            "retrieval_mode": retrieval_mode,
                            "top_k": top_k
                        }
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        # Display answer
                        st.markdown("### 📝 Answer")
                        st.markdown(f'<div class="answer-box">{result["answer"]}</div>', 
                                  unsafe_allow_html=True)
                        
                        # Display citations
                        if result['citations']:
                            st.markdown("### 📚 Sources")
                            for i, citation in enumerate(result['citations'], 1):
                                with st.expander(f"📄 {citation['title']}", expanded=False):
                                    st.markdown(f"**Snippet:** {citation['snippet']}")
                                    if citation.get('url'):
                                        st.markdown(f"[🔗 View in Google Drive]({citation['url']})")
                        
                        # Display metadata
                        with st.expander("ℹ️ Response Metadata", expanded=False):
                            st.json(result.get('metadata', {}))
                    
                    else:
                        error_detail = response.json().get('detail', 'Unknown error')
                        st.error(f"❌ Error: {error_detail}")
                
                except requests.exceptions.ConnectionError:
                    st.error(
                        "❌ Cannot connect to the API server. "
                        "Please ensure the FastAPI server is running on http://localhost:8000"
                    )
                except Exception as e:
                    st.error(f"❌ An error occurred: {str(e)}")
        else:
            st.warning("⚠️ Please enter a question")

with col2:
    st.header("📖 How to Use")
    
    st.markdown("""
    1. **Configure Google Drive:**
       - Enter your Google Drive folder ID in the sidebar
       - Click "Ingest Documents" to load PDFs
    
    2. **Ask Questions:**
       - Type your question in the text area
       - Click "Get Answer" to search and generate response
    
    3. **Adjust Settings:**
       - Choose retrieval mode (Hybrid or ELSER-only)
       - Adjust the number of documents to retrieve
    
    4. **View Results:**
       - Read the generated answer
       - Check source citations for verification
       - Expand metadata for technical details
    """)
    
    st.divider()
    
    st.markdown("### 🎯 Tips")
    st.info(
        "• Be specific in your questions\n"
        "• Use hybrid mode for best results\n"
        "• Check citations to verify answers\n"
        "• Re-ingest documents after updates"
    )

# Footer
st.divider()
st.markdown(
    """
    <div style="text-align: center; color: #888;">
        RAG System v1.0 | Built with Elasticsearch & Open LLMs
    </div>
    """,
    unsafe_allow_html=True
)