"""
Enhanced AWR Report RAG System using LangGraph
Analyzes Oracle AWR reports with conversation memory, caching, and token tracking
"""

import os
import re
import json
import pickle
import hashlib
from datetime import datetime
from pathlib import Path
from typing import TypedDict, Annotated, List, Dict, Any
from bs4 import BeautifulSoup
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.callbacks import get_openai_callback
from langgraph.graph import StateGraph, END
import operator
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('awr_rag.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class TokenTracker:
    """Track token usage across operations"""
    
    def __init__(self):
        self.embedding_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_cost = 0.0
        self.operations = []
    
    def add_embedding_operation(self, tokens: int, cost: float = 0.0):
        """Track embedding operation"""
        self.embedding_tokens += tokens
        self.total_cost += cost
        self.operations.append({
            'type': 'embedding',
            'tokens': tokens,
            'cost': cost,
            'timestamp': datetime.now().isoformat()
        })
    
    def add_llm_operation(self, prompt_tokens: int, completion_tokens: int, cost: float = 0.0):
        """Track LLM operation"""
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_cost += cost
        self.operations.append({
            'type': 'llm',
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'total_tokens': prompt_tokens + completion_tokens,
            'cost': cost,
            'timestamp': datetime.now().isoformat()
        })
    
    def get_summary(self) -> Dict[str, Any]:
        """Get token usage summary"""
        total_llm_tokens = self.prompt_tokens + self.completion_tokens
        return {
            'embedding_tokens': self.embedding_tokens,
            'llm_prompt_tokens': self.prompt_tokens,
            'llm_completion_tokens': self.completion_tokens,
            'total_llm_tokens': total_llm_tokens,
            'total_tokens': self.embedding_tokens + total_llm_tokens,
            'total_cost': self.total_cost,
            'operations_count': len(self.operations)
        }
    
    def print_summary(self):
        """Print formatted token usage summary"""
        summary = self.get_summary()
        print("\n" + "=" * 70)
        print("TOKEN USAGE SUMMARY")
        print("=" * 70)
        print(f"Embedding Tokens:        {summary['embedding_tokens']:,}")
        print(f"LLM Prompt Tokens:       {summary['llm_prompt_tokens']:,}")
        print(f"LLM Completion Tokens:   {summary['llm_completion_tokens']:,}")
        print(f"Total LLM Tokens:        {summary['total_llm_tokens']:,}")
        print(f"Total Tokens (All):      {summary['total_tokens']:,}")
        print(f"Total Operations:        {summary['operations_count']}")
        if summary['total_cost'] > 0:
            print(f"Estimated Cost:          ${summary['total_cost']:.4f}")
        print("=" * 70 + "\n")


class AgentState(TypedDict):
    """State for the LangGraph agent"""
    messages: Annotated[List, operator.add]
    context: str
    question: str
    answer: str
    conversation_history: List[Dict[str, str]]


class AWRReportRAG:
    """Enhanced RAG system for AWR reports with monitoring capabilities"""
    
    def __init__(self, azure_endpoint: str = None, api_key: str = None,
                 api_version: str = "2024-02-15-preview",
                 llm_deployment: str = None, embedding_deployment: str = None,
                 cache_dir: str = ".awr_cache"):
        """Initialize the RAG system with Azure OpenAI"""
        self.azure_endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        self.api_version = api_version
        self.llm_deployment = llm_deployment or os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT", "gpt-4")
        self.embedding_deployment = embedding_deployment or os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        if not self.azure_endpoint or not self.api_key:
            raise ValueError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set")
        
        # Initialize Azure OpenAI LLM
        self.llm = AzureChatOpenAI(
            azure_endpoint=self.azure_endpoint,
            api_key=self.api_key,
            api_version=self.api_version,
            deployment_name=self.llm_deployment,
            temperature=0
        )
        
        # Initialize Azure OpenAI Embeddings
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=self.azure_endpoint,
            api_key=self.api_key,
            api_version=self.api_version,
            deployment=self.embedding_deployment
        )
        
        self.vectorstore = None
        self.conversation_history = []
        self.token_tracker = TokenTracker()
        self.current_report_hash = None
        self.report_metadata = {}
        self.graph = self._build_graph()
        
        logger.info("AWR RAG system initialized")
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate hash of file for caching"""
        hasher = hashlib.md5()
        with open(file_path, 'rb') as f:
            hasher.update(f.read())
        return hasher.hexdigest()
    
    def _parse_html_awr(self, content: str) -> str:
        """Parse HTML AWR report"""
        try:
            soup = BeautifulSoup(content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            
            logger.info(f"Parsed HTML AWR report: {len(text)} characters")
            return text
        except Exception as e:
            logger.error(f"Error parsing HTML: {e}")
            raise
    
    def _extract_awr_metadata(self, content: str) -> Dict[str, str]:
        """Extract key metadata from AWR report"""
        metadata = {}
        
        # Extract database info
        db_match = re.search(r'DB Name\s+([^\s]+)', content)
        if db_match:
            metadata['db_name'] = db_match.group(1)
        
        # Extract instance info
        inst_match = re.search(r'Instance\s+([^\s]+)', content)
        if inst_match:
            metadata['instance'] = inst_match.group(1)
        
        # Extract snapshot info
        snap_match = re.search(r'Snap Id\s+(\d+)', content)
        if snap_match:
            metadata['snap_id'] = snap_match.group(1)
        
        # Extract time range
        time_match = re.search(r'Begin Snap:.*?(\d{2}-\w{3}-\d{2}\s+\d{2}:\d{2})', content)
        if time_match:
            metadata['begin_time'] = time_match.group(1)
        
        logger.info(f"Extracted metadata: {metadata}")
        return metadata
    
    def parse_awr_report(self, file_path: str) -> str:
        """Load and parse AWR report (HTML or text)"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # Detect format and parse accordingly
            if '<html' in content.lower() or '<body' in content.lower():
                logger.info("Detected HTML format")
                content = self._parse_html_awr(content)
            else:
                logger.info("Detected text format")
            
            # Extract metadata
            self.report_metadata = self._extract_awr_metadata(content)
            
            print(f"✓ Loaded AWR report: {len(content)} characters")
            return content
        except Exception as e:
            logger.error(f"Error loading AWR report: {e}")
            raise Exception(f"Error loading AWR report: {e}")
    
    def _get_cache_path(self, file_hash: str) -> Path:
        """Get cache file path for given hash"""
        return self.cache_dir / f"vectorstore_{file_hash}.pkl"
    
    def _load_cached_vectorstore(self, file_hash: str) -> bool:
        """Load vectorstore from cache if available"""
        cache_path = self._get_cache_path(file_hash)
        
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    self.vectorstore = pickle.load(f)
                logger.info(f"Loaded vectorstore from cache: {cache_path}")
                print("✓ Loaded vectorstore from cache (0 tokens used)")
                return True
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
                return False
        return False
    
    def _save_vectorstore_cache(self, file_hash: str):
        """Save vectorstore to cache"""
        cache_path = self._get_cache_path(file_hash)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(self.vectorstore, f)
            logger.info(f"Saved vectorstore to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    
    def create_vector_store(self, awr_content: str, file_hash: str):
        """Create vector store from AWR content with caching"""
        # Try to load from cache first
        if self._load_cached_vectorstore(file_hash):
            return
        
        # Split AWR report into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_text(awr_content)
        logger.info(f"Created {len(chunks)} chunks from AWR report")
        print(f"✓ Created {len(chunks)} chunks from AWR report")
        
        # Estimate tokens for embedding (rough estimate: 1 token ≈ 4 chars)
        total_chars = sum(len(chunk) for chunk in chunks)
        estimated_tokens = total_chars // 4
        
        print(f"🔄 Creating embeddings (estimated {estimated_tokens:,} tokens)...")
        
        # Create vector store
        try:
            self.vectorstore = FAISS.from_texts(chunks, self.embeddings)
            
            # Track token usage (approximate for embeddings)
            self.token_tracker.add_embedding_operation(estimated_tokens)
            
            logger.info(f"Vector store created, estimated {estimated_tokens} tokens used")
            print(f"✓ Vector store created (~{estimated_tokens:,} tokens used for embeddings)")
            
            # Save to cache
            self._save_vectorstore_cache(file_hash)
            
        except Exception as e:
            logger.error(f"Error creating vector store: {e}")
            raise
    
    def retrieve_context(self, state: AgentState) -> AgentState:
        """Retrieve relevant context from AWR report"""
        question = state["question"]
        
        # Search for relevant chunks
        docs = self.vectorstore.similarity_search(question, k=5)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        state["context"] = context
        logger.info(f"Retrieved {len(docs)} relevant chunks for question")
        return state
    
    def generate_answer(self, state: AgentState) -> AgentState:
        """Generate answer using LLM with context and conversation history"""
        question = state["question"]
        context = state["context"]
        conversation_history = state.get("conversation_history", [])
        
        # Build conversation context
        history_text = ""
        if conversation_history:
            recent_history = conversation_history[-3:]  # Last 3 exchanges
            history_text = "\n\nRecent conversation:\n"
            for h in recent_history:
                history_text += f"Q: {h['question']}\nA: {h['answer']}\n"
        
        # Create system message
        system_msg = """You are an Oracle database performance expert analyzing an AWR (Automatic Workload Repository) report.
Your role is to provide accurate, actionable insights based on the AWR data provided."""
        
        # Create prompt
        prompt = f"""Based on the following sections from the AWR report:

{context}
{history_text}

Current Question: {question}

Please provide a detailed answer that:
1. Directly answers the question
2. References specific metrics from the AWR report when available
3. Provides actionable recommendations if applicable
4. Explains technical terms clearly
5. Considers the conversation history if relevant

Answer:"""

        # Track tokens
        messages = [
            SystemMessage(content=system_msg),
            HumanMessage(content=prompt)
        ]
        
        print("🔄 Generating answer...")
        
        try:
            # Use callback to track tokens
            with get_openai_callback() as cb:
                response = self.llm.invoke(messages)
                
                # Track token usage
                self.token_tracker.add_llm_operation(
                    prompt_tokens=cb.prompt_tokens,
                    completion_tokens=cb.completion_tokens,
                    cost=cb.total_cost
                )
                
                logger.info(f"LLM response generated: {cb.prompt_tokens} prompt + {cb.completion_tokens} completion tokens")
                print(f"✓ Answer generated ({cb.prompt_tokens:,} prompt + {cb.completion_tokens:,} completion = {cb.total_tokens:,} tokens)")
        
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            # Fallback without callback
            response = self.llm.invoke(messages)
            print("✓ Answer generated (token tracking unavailable)")
        
        state["answer"] = response.content
        state["messages"].append(HumanMessage(content=question))
        state["messages"].append(AIMessage(content=response.content))
        
        return state
    
    def _build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("retrieve", self.retrieve_context)
        workflow.add_node("generate", self.generate_answer)
        
        # Add edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        
        return workflow.compile()
    
    def ask(self, question: str) -> str:
        """Ask a question about the AWR report"""
        if not self.vectorstore:
            return "Please load an AWR report first using load_report()"
        
        logger.info(f"Processing question: {question}")
        
        # Create initial state
        initial_state = {
            "messages": [],
            "context": "",
            "question": question,
            "answer": "",
            "conversation_history": self.conversation_history.copy()
        }
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        # Update conversation history
        self.conversation_history.append({
            "question": question,
            "answer": result["answer"],
            "timestamp": datetime.now().isoformat()
        })
        
        # Keep only last 10 conversations
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
        
        return result["answer"]
    
    def load_report(self, file_path: str):
        """Load AWR report and prepare for querying"""
        print("\n🔄 Loading AWR report...")
        
        # Calculate file hash for caching
        file_hash = self._calculate_file_hash(file_path)
        self.current_report_hash = file_hash
        
        # Parse report
        content = self.parse_awr_report(file_path)
        
        print("🔄 Creating/loading vector store...")
        self.create_vector_store(content, file_hash)
        
        # Reset conversation history for new report
        self.conversation_history = []
        
        print("✅ AWR report loaded and ready for queries!\n")
        
        # Show metadata if available
        if self.report_metadata:
            print("📊 Report Metadata:")
            for key, value in self.report_metadata.items():
                print(f"   {key}: {value}")
            print()
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        logger.info("Conversation history cleared")
        print("✓ Conversation history cleared")
    
    def show_history(self):
        """Show conversation history"""
        if not self.conversation_history:
            print("No conversation history yet.")
            return
        
        print("\n" + "=" * 70)
        print("CONVERSATION HISTORY")
        print("=" * 70)
        for i, entry in enumerate(self.conversation_history, 1):
            print(f"\n[{i}] Q: {entry['question']}")
            print(f"    A: {entry['answer'][:100]}...")
        print("=" * 70 + "\n")
    
    def get_summary(self) -> str:
        """Get an executive summary of the AWR report"""
        return self.ask(
            "Provide an executive summary of this AWR report including: "
            "key performance metrics, top wait events, resource bottlenecks, "
            "and critical issues that need attention."
        )
    
    def get_recommendations(self) -> str:
        """Get optimization recommendations"""
        return self.ask(
            "Based on this AWR report, what are the top 5 optimization "
            "recommendations? Prioritize by potential impact."
        )


def main():
    """Main command-line interface"""
    print("=" * 70)
    print("AWR Report RAG System - Oracle Performance Analyzer")
    print("Enhanced with: Conversation Memory, Caching, Token Tracking")
    print("=" * 70)
    
    # Check for Azure OpenAI credentials
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    llm_deployment = os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT")
    embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    
    if not azure_endpoint or not api_key:
        print("\n⚠️  Azure OpenAI credentials not set in environment variables")
        azure_endpoint = input("Enter Azure OpenAI Endpoint: ").strip()
        api_key = input("Enter Azure OpenAI API Key: ").strip()
        llm_deployment = input("Enter LLM Deployment Name (e.g., gpt-4): ").strip()
        embedding_deployment = input("Enter Embedding Deployment Name (e.g., text-embedding-ada-002): ").strip()
        
        if not all([azure_endpoint, api_key, llm_deployment, embedding_deployment]):
            print("Error: All Azure OpenAI credentials are required")
            return
    
    # Initialize RAG system
    try:
        rag = AWRReportRAG(
            azure_endpoint=azure_endpoint,
            api_key=api_key,
            llm_deployment=llm_deployment,
            embedding_deployment=embedding_deployment
        )
    except Exception as e:
        print(f"Error initializing RAG system: {e}")
        logger.error(f"Initialization error: {e}")
        return
    
    # Get AWR report file
    print("\n📁 AWR Report File")
    file_path = input("Enter path to AWR report file (HTML or text): ").strip()
    
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return
    
    # Load the report
    try:
        rag.load_report(file_path)
    except Exception as e:
        print(f"Error loading report: {e}")
        logger.error(f"Report loading error: {e}")
        return
    
    # Interactive query loop
    print("\n" + "=" * 70)
    print("Commands:")
    print("  - Ask any question about the AWR report")
    print("  - 'summary' - Get executive summary")
    print("  - 'recommendations' - Get optimization suggestions")
    print("  - 'history' - Show conversation history")
    print("  - 'clear' - Clear conversation history")
    print("  - 'tokens' - Show token usage summary")
    print("  - 'reload' - Load a different AWR report")
    print("  - 'quit' or 'exit' - End session")
    print("=" * 70 + "\n")
    
    while True:
        question = input("\n❓ Your question: ").strip()
        
        if not question:
            continue
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n📊 Final Statistics:")
            rag.token_tracker.print_summary()
            print("👋 Goodbye!")
            break
        
        if question.lower() == 'tokens':
            rag.token_tracker.print_summary()
            continue
        
        if question.lower() == 'history':
            rag.show_history()
            continue
        
        if question.lower() == 'clear':
            rag.clear_history()
            continue
        
        if question.lower() == 'reload':
            file_path = input("Enter path to new AWR report file: ").strip()
            if os.path.exists(file_path):
                try:
                    rag.load_report(file_path)
                except Exception as e:
                    print(f"Error loading report: {e}")
            else:
                print(f"Error: File not found: {file_path}")
            continue
        
        print("\n🤔 Analyzing AWR report...\n")
        
        try:
            if question.lower() == 'summary':
                answer = rag.get_summary()
            elif question.lower() in ['recommendations', 'recommend']:
                answer = rag.get_recommendations()
            else:
                answer = rag.ask(question)
            
            print("\n💡 Answer:")
            print("-" * 70)
            print(answer)
            print("-" * 70)
            
        except Exception as e:
            print(f"Error: {e}")
            logger.error(f"Query error: {e}")


if __name__ == "__main__":
    main()
